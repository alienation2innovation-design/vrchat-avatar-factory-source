"""Re-split the UpperArm/LowerArm weights in the elbow band by a MEASURED
smooth function of position along the arm -- weights only.

Codex (2026-09-27): demonstrate weighting vs topology before subdividing.
`blender_scripts/qa/elbow_cause_probe.py` did, on the accepted neutral
candidate e98e90a6 (docs/r14/evidence/replay-r1/deformation/
elbow-cause-e98e90a6.json): a smoothstep re-split of the pair mass cut the
flex 90+120 intersection-curve length Left 45.9 -> 29.2 mm, Right 47.9 ->
22.3 mm, and folds 11 -> 3 and 2 -> 1; subdividing the crease made it worse
(111-217 mm). So the correction is a weight re-split, and nothing else.

PER SIDE, the half-width and centre shift are chosen HERE, on this
candidate, from the same grid the probe searched, by the lowest total
(intersection length mm + folded faces) over flex 90 and 120, posed by the
probe's own numpy skinning. In the band (UpperArm+LowerArm mass > 0.3 within
70 mm of the elbow joint) the pair mass is kept per vertex and only its
split changes; every other group, every coordinate, UV, material and shape
key is left exactly as it was.

REFUSES unless: coordinates, UV layers, face materials and shape keys are
unchanged (digests); every non-band weight is unchanged; every band vertex's
pair mass is preserved within 1e-6; and, re-measured on the WRITTEN weights,
no side at any flex angle has more intersection length or more folded faces
than before. The neutral mesh is untouched, so the accepted appearance is.

    blender -b --python blender_scripts/authoring/arm/elbow_weight_resplit.py -- \
        --subject <rigged.blend> --out <dir>
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
REPO = HERE.parent.parent.parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

SCHEMA = "af-elbow-weight-resplit/1"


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
    from mathutils import Quaternion, Vector
    from blender_scripts.qa import elbow_cause_probe as ECP
    sys.path.insert(0, str(REPO / "blender_scripts" / "qa"))
    import arm_deformation_board as AB
    from blender_scripts.authoring.hand import prune_material_slots as PMS

    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {argv[i].lstrip("-").replace("-", "_"): argv[i + 1] for i in range(0, len(argv) - 1, 2)}
    subject, out = Path(a["subject"]).resolve(), Path(a["out"]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.open_mainfile(filepath=str(subject), load_ui=False)
    body = bpy.data.objects[a.get("mesh", "Beeruz_Body")]
    arm, _m = AB._find_rig()
    me = body.data
    before = PMS.digests(body)
    before["shape_keys"] = shape_key_digest(body.data)
    report = {"schema": SCHEMA, "subject": {"path": subject.as_posix(), "sha256": _sha(subject)},
              "evidence": "docs/r14/evidence/replay-r1/deformation/elbow-cause-e98e90a6.json",
              "grid": {"half_widths_mm": list(ECP.HALF_WIDTHS_MM), "shifts_mm": list(ECP.SHIFTS_MM)},
              "sides": {}, "refusals": []}
    Mw = np.array(body.matrix_world)
    rest = np.array([np.array(v.co) for v in me.vertices]) @ Mw[:3, :3].T + Mw[:3, 3]
    gname = {g.index: g.name for g in body.vertex_groups}
    W = {v.index: {gname[g.group]: g.weight for g in v.groups if g.weight > 0.0} for v in me.vertices}
    W_before = {k: dict(v) for k, v in W.items()}
    nv = len(rest)

    def bone_mats():
        A = np.array(arm.matrix_world)
        return {pb.name: A @ np.array(pb.matrix) @ np.linalg.inv(np.array(pb.bone.matrix_local)) @ np.linalg.inv(A)
                for pb in arm.pose.bones}

    plans = {}
    for side in ("Left", "Right"):
        if side + "LowerArm" not in arm.data.bones:
            continue
        names = AB._bone_names(arm, side)
        axes = AB._derive_axes(arm, side, names)
        upper, lower = names["upper"], names["lower"]
        A = np.array(arm.matrix_world)
        head = lambda b: (A @ np.append(np.array(arm.data.bones[b].head_local), 1.0))[:3]      # noqa: E731
        tail = lambda b: (A @ np.append(np.array(arm.data.bones[b].tail_local), 1.0))[:3]      # noqa: E731
        joint = head(lower)
        u_dir = (joint - head(upper)) / np.linalg.norm(joint - head(upper))
        l_dir = (tail(lower) - joint) / np.linalg.norm(tail(lower) - joint)
        axis = (u_dir + l_dir) / np.linalg.norm(u_dir + l_dir)
        station = (rest - joint) @ axis * 1000.0
        dist = np.linalg.norm(rest - joint, axis=1) * 1000.0
        pair = np.array([W[i].get(upper, 0.0) + W[i].get(lower, 0.0) for i in range(nv)])
        band = np.where((pair > ECP.PAIR_MIN) & (dist < ECP.BAND_MM))[0]
        near = sorted(np.where(dist < ECP.MEASURE_MM)[0].tolist())
        rm = {v: k for k, v in enumerate(near)}
        nset = set(near)
        faces = [tuple(rm[v] for v in p.vertices) for p in me.polygons if all(v in nset for v in p.vertices)]
        mats = {}
        for deg in ECP.ANGLES:
            for pb in arm.pose.bones:
                pb.rotation_mode = "QUATERNION"
                pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
            local = arm.data.bones[lower].matrix_local.to_3x3().inverted() @ Vector(axes["flex_axis"])
            arm.pose.bones[lower].rotation_quaternion = Quaternion(local.normalized(), math.radians(deg))
            bpy.context.view_layer.update()
            mats[deg] = bone_mats()
        for pb in arm.pose.bones:
            pb.rotation_quaternion = Quaternion((1, 0, 0, 0))
        bpy.context.view_layer.update()

        def measure(Wv):
            res = {}
            for deg in ECP.ANGLES:
                f, c, L = ECP.defects(faces, ECP.skin(rest, Wv, mats[deg], near))
                res["flex%d" % deg] = {"folded": f, "self_intersecting": c, "intersection_length_mm": L}
            return res

        def with_split(hw, sh):
            Wv = dict(W)
            u, l = ECP.split_weights(station[band], pair[band], hw, sh)
            for k, i in enumerate(band):
                d = dict(W[i])
                d[upper], d[lower] = float(u[k]), float(l[k])
                Wv[i] = d
            return Wv

        base = measure(W)
        score = lambda m: sum(v["intersection_length_mm"] + v["folded"] for v in m.values())   # noqa: E731
        best, best_m = None, None
        for hw in ECP.HALF_WIDTHS_MM:
            for sh in ECP.SHIFTS_MM:
                m = measure(with_split(hw, sh))
                if best_m is None or score(m) < score(best_m):
                    best, best_m = (hw, sh), m
        plans[side] = {"upper": upper, "lower": lower, "band": band, "station": station, "pair": pair,
                       "choice": best, "base": base, "chosen": best_m, "faces": faces, "near": near,
                       "mats": mats}
        report["sides"][side] = {"band_vertices": int(len(band)), "half_width_mm": best[0], "shift_mm": best[1],
                                 "before": base, "predicted": best_m,
                                 "rule": "min over the grid of (intersection length mm + folded faces), flex 90 + 120"}

    # --- write the chosen split -------------------------------------------------
    for side, pl in plans.items():
        gu = body.vertex_groups[pl["upper"]]
        gl = body.vertex_groups[pl["lower"]]
        u, l = ECP.split_weights(pl["station"][pl["band"]], pl["pair"][pl["band"]], *pl["choice"])
        for k, i in enumerate(pl["band"]):
            gu.add([int(i)], float(u[k]), "REPLACE")
            gl.add([int(i)], float(l[k]), "REPLACE")
    me.update()

    # --- re-read what was WRITTEN and prove it ------------------------------------
    W_after = {v.index: {gname[g.group]: g.weight for g in v.groups if g.weight > 0.0} for v in me.vertices}
    band_all = {int(i) for pl in plans.values() for i in pl["band"]}
    changed_outside = [i for i in range(nv) if i not in band_all and W_after[i] != W_before[i]]
    mass_err = 0.0
    other_changed = 0
    for side, pl in plans.items():
        for i in pl["band"]:
            i = int(i)
            b0 = W_before[i].get(pl["upper"], 0.0) + W_before[i].get(pl["lower"], 0.0)
            b1 = W_after[i].get(pl["upper"], 0.0) + W_after[i].get(pl["lower"], 0.0)
            mass_err = max(mass_err, abs(b1 - b0))
            o0 = {g: w for g, w in W_before[i].items() if g not in (pl["upper"], pl["lower"])}
            o1 = {g: w for g, w in W_after[i].items() if g not in (pl["upper"], pl["lower"])}
            other_changed += int(o0 != o1)
    report["preservation"] = {"weights_changed_outside_band": len(changed_outside),
                              "band_pair_mass_max_error": mass_err,
                              "band_other_groups_changed": other_changed}
    if changed_outside:
        report["refusals"].append("%d weights changed outside the elbow band" % len(changed_outside))
    if mass_err > 1e-6:
        report["refusals"].append("pair mass moved by %.3g" % mass_err)
    if other_changed:
        report["refusals"].append("%d band vertices changed a group other than the pair" % other_changed)
    for side, pl in plans.items():
        written = {}
        for deg in ECP.ANGLES:
            f, c, L = ECP.defects(pl["faces"], ECP.skin(rest, W_after, pl["mats"][deg], pl["near"]))
            written["flex%d" % deg] = {"folded": f, "self_intersecting": c, "intersection_length_mm": L}
        report["sides"][side]["written"] = written
        for k, v in written.items():
            b = pl["base"][k]
            if v["intersection_length_mm"] > b["intersection_length_mm"] + 1e-6 or v["folded"] > b["folded"]:
                report["refusals"].append("%s %s got worse: %s -> %s" % (side, k, b, v))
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
            blend, stage="arm elbow_weight_resplit", extra={"report": str(out / "elbow_weight_resplit.json")}))
    (out / "elbow_weight_resplit.json").write_text(json.dumps(report, indent=1, default=float) + "\n",
                                                   encoding="utf-8")
    print(json.dumps({s: {k: v[k] for k in ("half_width_mm", "shift_mm", "before", "written")}
                      for s, v in report["sides"].items() if "written" in v}, default=float))
    print("refusals:", report["refusals"])
    return 1 if report["refusals"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
