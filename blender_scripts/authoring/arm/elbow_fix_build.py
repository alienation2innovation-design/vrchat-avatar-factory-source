"""Build an elbow-fix CANDIDATE: re-authored UpperArm/LowerArm weights in the elbow band, nothing else.

    blender -b --factory-startup --python elbow_fix_build.py -- --blend <base copy> --fit <weight_fit json>
        --out <candidate.blend> [--weights <npz of per-vertex lower share from a refinement>] [--label T]

The weight law is elbow_common.ramp_weights (optionally followed by a per-vertex delta table from the refinement
stage). Only the UpperArm and LowerArm vertex-group entries of vertices inside the elbow band are written; the pair
mass (UpperArm + LowerArm) of every vertex is preserved. REFUSES to save unless, measured against the source blend
opened in the same run:
  * every vertex coordinate of every mesh is byte-identical (neutral surface delta 0);
  * every (vertex, group) weight outside the touched set is identical (touched set = band vertices of each side and
    those two groups on that side);
  * shape-key names/coordinates, UV coordinates, material indices, polygon/vertex counts, and the armature (head/tail/
    roll/matrix of every bone) are identical;
  * the evaluated rest surface, before vs after, differs by less than 5e-4 mm (one float32 ulp at 1 m = 1.2e-4 mm).
The report lists touched vertices, frozen sets, before/after crossing metrics on every pose, and hashes.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import bpy

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import elbow_common as C

argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
src = Path(A["blend"]).resolve()
out = Path(A["out"]).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
fit = json.loads(Path(A["fit"]).read_text(encoding="utf-8"))
LABEL = A.get("label", "elbow-fix")
if out.resolve() == src.resolve() or "codex-arm-chain" in str(out) or "prepared" in str(out):
    raise SystemExit("REFUSED: output must be a new file under the elbow-fix lane dir")
if "elbow-fix" not in out.as_posix():
    raise SystemExit("REFUSED: output must live under builds/_work/arm-v4-lanes/elbow-fix/")

sha_src = hashlib.sha256(src.read_bytes()).hexdigest()
rig = C.init(src)
body = rig.body


def h(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def snapshot():
    snap = {"objects": {}}
    for o in bpy.data.objects:
        e = {"type": o.type, "matrix": h(np.array(o.matrix_world))}
        if o.type == "MESH":
            me = o.data
            co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get("co", co)
            e["co"] = h(co); e["nv"] = len(me.vertices); e["np"] = len(me.polygons)
            e["mat_idx"] = h(np.array([p.material_index for p in me.polygons]))
            e["uv"] = {}
            for uv in me.uv_layers:
                a = np.empty(len(uv.data) * 2); uv.data.foreach_get("uv", a); e["uv"][uv.name] = h(a)
            e["shape_keys"] = {}
            if me.shape_keys:
                for kb in me.shape_keys.key_blocks:
                    a = np.empty(len(kb.data) * 3); kb.data.foreach_get("co", a)
                    e["shape_keys"][kb.name] = h(a) + ":%.6f" % kb.value
            e["groups"] = [g.name for g in o.vertex_groups]
            dense = np.zeros((len(me.vertices), len(o.vertex_groups)))
            for v in me.vertices:
                for g in v.groups:
                    dense[v.index, g.group] = g.weight
            e["_dense"] = dense
            e["modifiers"] = [(m.type, m.name) for m in o.modifiers]
        if o.type == "ARMATURE":
            e["bones"] = {b.name: h(np.concatenate([np.array(b.head_local), np.array(b.tail_local), np.array(b.matrix_local).ravel(), [b.roll if hasattr(b, "roll") else 0.0]]))
                          for b in o.data.bones}
            e["pose_rest"] = all(np.allclose(np.array(pb.matrix_basis), np.eye(4)) for pb in o.pose.bones)
        snap["objects"][o.name] = e
    return snap


def rest_eval():
    rig.clear_pose()
    dg = bpy.context.evaluated_depsgraph_get()
    res = {}
    for o in bpy.data.objects:
        if o.type == "MESH":
            ev = o.evaluated_get(dg); m = ev.to_mesh()
            co = np.empty(len(m.vertices) * 3); m.vertices.foreach_get("co", co); res[o.name] = co.reshape(-1, 3).copy()
            ev.to_mesh_clear()
    return res


before = snapshot()
rest_before = rest_eval()

# ---------------------------------------------------------------- new weights
W = rig.W0.copy()
touched = {}
for side in ("Left", "Right"):
    f = fit["sides"][side]
    W, mask = C.ramp_weights(side, f["hw_knots"], f["sh_knots"], base=W)
    touched[side] = mask
delta_file = A.get("delta")
if delta_file:
    d = json.loads(Path(delta_file).read_text(encoding="utf-8"))
    for side, rows in d["sides"].items():
        S = rig.sides[side]
        ui, li = rig.gidx[S["names"]["upper"]], rig.gidx[S["names"]["lower"]]
        for vi, lower in rows.items():
            vi = int(vi)
            pair = rig.W0[vi, ui] + rig.W0[vi, li]
            W[vi, li] = min(max(float(lower), 0.0), pair); W[vi, ui] = pair - W[vi, li]
            touched[side][vi] = True

# metrics before/after on every pose (numpy LBS, validated to <0.001 mm against Blender in the lab)
rows_before, rows_after = {}, {}
for fam, label, subj, mats in C.POSES:
    for side in ("Left", "Right"):
        if subj is not None and subj != side:
            continue
        vs = C.ROI[side]["vset"]
        Pb = rig.rest.copy(); Pb[vs] = rig.skin(rig.W0, mats, vs)
        Pa = rig.rest.copy(); Pa[vs] = rig.skin(W, mats, vs)
        rows_before["%s|%s" % (label, side)] = C.metrics(side, Pb, Pb)
        rows_after["%s|%s" % (label, side)] = C.metrics(side, Pa, Pb)

# ---------------------------------------------------------------- write vertex groups
me = body.data
vg = body.vertex_groups
changed = {}
for side in ("Left", "Right"):
    S = rig.sides[side]
    ui, li = rig.gidx[S["names"]["upper"]], rig.gidx[S["names"]["lower"]]
    idx = np.where(touched[side])[0]
    n = 0
    for i in idx:
        for col in (ui, li):
            new = float(W[i, col]); old = float(rig.W0[i, col])
            if abs(new - old) < 1e-9:
                continue
            g = vg[col]
            if new > 1e-6:
                g.add([int(i)], new, "REPLACE")
            elif old > 0:
                g.remove([int(i)])
            n += 1
    changed[side] = int(len(idx))
me.update()

after = snapshot()
rest_after = rest_eval()

# ---------------------------------------------------------------- freeze verification
problems = []
for name, b in before["objects"].items():
    a = after["objects"][name]
    for k in ("type", "matrix", "co", "nv", "np", "mat_idx", "uv", "shape_keys", "groups", "modifiers", "bones", "pose_rest"):
        if k in b and b[k] != a.get(k):
            problems.append("%s.%s changed" % (name, k))
    if "_dense" in b:
        db, da = b["_dense"], a["_dense"]
        diff = np.abs(db - da) > 1e-9
        if name != "Beeruz_Body":
            if diff.any():
                problems.append("%s weights changed" % name)
        else:
            allowed = np.zeros_like(diff)
            for side in ("Left", "Right"):
                S = rig.sides[side]
                cols = [rig.gidx[S["names"]["upper"]], rig.gidx[S["names"]["lower"]]]
                for c in cols:
                    allowed[touched[side], c] = True
            bad = diff & ~allowed
            if bad.any():
                problems.append("body weights changed outside touched set: %d entries" % int(bad.sum()))
            ui_li = [(rig.gidx[rig.sides[s]["names"]["upper"]], rig.gidx[rig.sides[s]["names"]["lower"]]) for s in ("Left", "Right")]
            pm = 0.0
            for (ui, li) in ui_li:
                pm = max(pm, float(np.abs((db[:, ui] + db[:, li]) - (da[:, ui] + da[:, li])).max()))
            if pm > 1e-5:
                problems.append("pair mass moved by %.2e" % pm)
            rowsum_move = float(np.abs(db.sum(1) - da.sum(1)).max())
            if rowsum_move > 1e-5:
                problems.append("row sum moved by %.2e" % rowsum_move)
            # read-back equals the intended dense matrix
            mism = float(np.abs(da - W).max())
            if mism > 2e-6:
                problems.append("read-back weights differ from intended by %.2e" % mism)
neutral_delta_mm = max(float(np.abs(rest_after[k] - rest_before[k]).max()) * 1000 for k in rest_before)
if neutral_delta_mm > 5e-4:   # float32 ulp at ~1 m is 1.2e-4 mm
    problems.append("evaluated rest surface moved by %.6f mm" % neutral_delta_mm)
print("freeze problems:", problems, "neutral delta mm", neutral_delta_mm, flush=True)
if problems:
    raise SystemExit("REFUSED to save: " + "; ".join(problems))

n_touched = {s: int(touched[s].sum()) for s in touched}
bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=False)
sha_out = hashlib.sha256(out.read_bytes()).hexdigest()

# touched vertex table (index -> lower share before/after)
tv = {}
for side in ("Left", "Right"):
    S = rig.sides[side]
    ui, li = rig.gidx[S["names"]["upper"]], rig.gidx[S["names"]["lower"]]
    idx = np.where(touched[side])[0]
    tv[side] = {"n": int(len(idx)), "max_abs_lower_change": round(float(np.abs(W[idx, li] - rig.W0[idx, li]).max()), 4),
                "mean_abs_lower_change": round(float(np.abs(W[idx, li] - rig.W0[idx, li]).mean()), 4),
                "station_mm_range": [round(float(C.ROI[side]["station"][idx].min()), 1), round(float(C.ROI[side]["station"][idx].max()), 1)],
                "vertices_with_weight_change_gt_0.01": int((np.abs(W[idx, li] - rig.W0[idx, li]) > 0.01).sum()),
                "indices": [int(i) for i in idx]}
report = {"schema": "af-elbow-fix-build/1", "label": LABEL,
          "source": {"path": src.as_posix(), "sha256": sha_src},
          "output": {"path": out.as_posix(), "sha256": sha_out},
          "fit": {"path": str(Path(A["fit"])), "sha256": hashlib.sha256(Path(A["fit"]).read_bytes()).hexdigest(), "sides": fit["sides"]},
          "delta_table": A.get("delta"),
          "touched": tv,
          "frozen": ["all vertex coordinates of every mesh (hash-identical)", "every shape key (names, coordinates, values)",
                     "UV layers, material indices, polygon and vertex counts", "every armature bone head/tail/roll/matrix; rest pose",
                     "all vertex-group weights except UpperArm/LowerArm of the touched band vertices of the same side",
                     "pair mass (UpperArm + LowerArm) of every vertex (max move <= 1e-5) and every row sum",
                     "cuff objects (weights and coordinates)"],
          "neutral_surface_delta_mm_evaluated_rest": neutral_delta_mm,
          "freeze_problems": problems,
          "metrics_before": rows_before, "metrics_after": rows_after,
          "body_shape_keys": rig.shape_keys}
Path(str(out) + ".report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
print("SAVED", out, sha_out, "touched", n_touched, flush=True)
print("<<<BUILD_OK>>>")
