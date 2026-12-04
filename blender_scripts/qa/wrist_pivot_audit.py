"""READ-ONLY: where does the rig pivot the hand, against where the hand's
anatomy says the wrist is, on ONE exact candidate?

For each side, in the forearm frame (station 0 = the forearm bone head,
along forearm head -> hand head, mm):

  * RIG: the hand bone's head/tail/roll, its bind matrix (`matrix_local`),
    its parent and connection, the forearm bone's tail, every child bone's
    head -- as the Armature modifier and Unity will use them;
  * DESIGNED JOINT: the approved hand part's OWN hand bone (its source rig),
    carried through the attach stage's recorded part->body matrix
    (`attach.json#/placement/matrix_part_to_body`) -- the joint the hand was
    designed to bend at, where the placement actually put it;
  * WEIGHT BOUNDARY: the station where skin weight passes from the forearm
    bone to the hand bone (the 50 % crossing of Hand/(Hand+LowerArm) over
    body vertices near the axis) -- where the SURFACE bends;
  * ELECTED WRIST: the c0 station (factory.limbs.wriststation);

and reports every pair's offset. Nothing is changed or saved.

    blender -b --factory-startup --python blender_scripts/qa/wrist_pivot_audit.py -- \\
        --subject <rigged.blend> --attach-left <attach.json> --attach-right <attach.json> \\
        --part-source-left <P-8k left .blend> --part-source-right <P-8k right .blend> \\
        --stations <c0 stations.json> --out <audit.json> [--mesh Beeruz_Body]
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def _args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    return {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _bone_world(arm, name):
    M = np.array(arm.matrix_world)
    b = arm.data.bones[name]
    ML = M @ np.array(b.matrix_local)
    return {"head": (M[:3, :3] @ np.array(b.head_local) + M[:3, 3]),
            "tail": (M[:3, :3] @ np.array(b.tail_local) + M[:3, 3]),
            "matrix": ML, "parent": b.parent.name if b.parent else None,
            "use_connect": bool(b.use_connect), "length_mm": float(b.length * 1000)}


def main() -> int:
    import bpy
    a = _args()
    subject = Path(a["subject"]).resolve()
    mesh = a.get("mesh") or "Beeruz_Body"
    stations = json.loads(Path(a["stations"]).read_text(encoding="utf-8"))
    rep = {"schema": "af-wrist-pivot-audit/1",
           "subject": {"path": subject.as_posix(), "sha256": _sha(subject)}, "sides": {}}
    # the part source rigs first (separate files)
    designed = {}
    for side in ("Left", "Right"):
        ps = Path(a["part_source_" + side.lower()]).resolve()
        bpy.ops.wm.open_mainfile(filepath=str(ps), load_ui=False)
        arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
        designed[side] = {"file": ps.as_posix(), "sha256": _sha(ps),
                          "hand": _bone_world(arm, side + "Hand")}
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    body = bpy.data.objects[mesh]
    me = body.data
    Mb = np.array(body.matrix_world)
    co = np.empty(len(me.vertices) * 3)
    me.vertices.foreach_get("co", co)
    W = co.reshape(-1, 3) @ Mb[:3, :3].T + Mb[:3, 3]
    gi = {g.name: g.index for g in body.vertex_groups}
    for side in ("Left", "Right"):
        fa = _bone_world(arm, side + "LowerArm")
        hd = _bone_world(arm, side + "Hand")
        o, ax = fa["head"], (hd["head"] - fa["head"]) / np.linalg.norm(hd["head"] - fa["head"])
        st = lambda p: float((np.asarray(p) - o) @ ax * 1000)               # noqa: E731
        radial = lambda p: float(np.linalg.norm((np.asarray(p) - o) - ax * ((np.asarray(p) - o) @ ax)) * 1000)  # noqa: E731
        att = json.loads(Path(a["attach_" + side.lower()]).read_text(encoding="utf-8"))
        P = np.array(att["placement"]["matrix_part_to_body"], dtype=np.float64)
        dh = designed[side]["hand"]
        d_head = P[:3, :3] @ dh["head"] + P[:3, 3]
        d_tail = P[:3, :3] @ dh["tail"] + P[:3, 3]
        # weight boundary near the axis
        wl = np.zeros(len(W)); wh = np.zeros(len(W))
        il, ih = gi.get(side + "LowerArm"), gi.get(side + "Hand")
        for v in me.vertices:
            for g in v.groups:
                if g.group == il:
                    wl[v.index] = g.weight
                elif g.group == ih:
                    wh[v.index] = g.weight
        rel = W - o
        sv = rel @ ax * 1000
        rv = np.linalg.norm(rel - np.outer(rel @ ax, ax), axis=1) * 1000
        near = (rv < 70) & ((wl + wh) > 0.5) & (sv > 60) & (sv < 260)
        frac = wh[near] / np.maximum(wl[near] + wh[near], 1e-9)
        bins = np.arange(60, 262, 2.0)
        prof = []
        for b0 in bins:
            m = (sv[near] >= b0) & (sv[near] < b0 + 2)
            prof.append(float(frac[m].mean()) if m.any() else np.nan)
        prof = np.array(prof)
        cross = None
        for i in range(len(prof) - 1):
            if np.isfinite(prof[i]) and np.isfinite(prof[i + 1]) and prof[i] < 0.5 <= prof[i + 1]:
                cross = float(bins[i] + 2 * (0.5 - prof[i]) / max(prof[i + 1] - prof[i], 1e-9))
                break
        children = {c.name: round(st((np.array(arm.matrix_world)[:3, :3] @ np.array(c.head_local)
                                      + np.array(arm.matrix_world)[:3, 3])), 2)
                    for c in arm.data.bones[side + "Hand"].children}
        W_el = stations[side]["wrist_mm"]
        rig_head = st(hd["head"])
        rep["sides"][side] = {
            "rig": {"hand_head_mm": round(rig_head, 3), "hand_tail_mm": round(st(hd["tail"]), 3),
                    "hand_tail_radial_mm": round(radial(hd["tail"]), 3),
                    "hand_length_mm": round(hd["length_mm"], 3), "hand_parent": hd["parent"],
                    "hand_use_connect": hd["use_connect"], "forearm_tail_mm": round(st(fa["tail"]), 3),
                    "forearm_length_mm": round(fa["length_mm"], 3),
                    "hand_bind_matrix": np.round(hd["matrix"], 6).tolist(),
                    "hand_children_head_mm": children},
            "designed_joint": {"from": "the approved part's own %sHand bone through attach placement" % side,
                               "part_source": designed[side]["file"], "part_source_sha256": designed[side]["sha256"],
                               "head_mm": round(st(d_head), 3), "head_radial_mm": round(radial(d_head), 3),
                               "tail_mm": round(st(d_tail), 3), "head_world_m": d_head.round(6).tolist(),
                               "tail_world_m": d_tail.round(6).tolist(),
                               "direction_vs_rig_hand_deg": round(float(np.degrees(np.arccos(np.clip(
                                   ((d_tail - d_head) / np.linalg.norm(d_tail - d_head)) @
                                   ((hd["tail"] - hd["head"]) / np.linalg.norm(hd["tail"] - hd["head"])), -1, 1)))), 3)},
            "weight_boundary_mm": (round(cross, 2) if cross is not None else None),
            "weight_profile_hand_fraction": {str(int(b)): (round(float(x), 3) if np.isfinite(x) else None)
                                             for b, x in zip(bins[::5], prof[::5])},
            "elected_wrist_mm": W_el,
            "offsets_mm": {"rig_head_minus_elected_wrist": round(rig_head - W_el, 3),
                           "rig_head_minus_designed_joint": round(rig_head - st(d_head), 3),
                           "designed_joint_minus_elected_wrist": round(st(d_head) - W_el, 3),
                           "weight_boundary_minus_rig_head": (round(cross - rig_head, 3) if cross else None),
                           "weight_boundary_minus_elected_wrist": (round(cross - W_el, 3) if cross else None)}}
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from factory.limbs import jointmove as JM
    for side, r in rep["sides"].items():
        tol = float(stations[side].get("uncertainty_mm") or 0.0)
        r["problems"] = JM.pivot_problems(r["rig"]["hand_head_mm"], r["designed_joint"]["head_mm"],
                                          r["elected_wrist_mm"], r["weight_boundary_mm"], tolerance_mm=tol)             if tol > 0 else ["no source uncertainty to judge the offsets by"]
        r["tolerance_mm"] = tol
    rep["verdict"] = "ALIGNED" if all(not r["problems"] for r in rep["sides"].values()) else "MISPLACED"
    out = Path(a["out"]).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    for s, r in rep["sides"].items():
        print(s, rep["verdict"], r["problems"], json.dumps({"rig_head": r["rig"]["hand_head_mm"], "designed": r["designed_joint"]["head_mm"],
                             "weights": r["weight_boundary_mm"], "elected": r["elected_wrist_mm"],
                             "offsets": r["offsets_mm"], "dir_deg": r["designed_joint"]["direction_vs_rig_hand_deg"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
