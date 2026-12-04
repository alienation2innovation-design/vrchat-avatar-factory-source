"""OPT-2 'elbow to the hinge plane': shoulder and wrist stay; ONLY the elbow bone joint moves, and the UpperArm/LowerArm
(+Shoulder) weight split is re-derived for the new elbow with the same routine that authored the approved split.
The neutral surface, shape keys, UVs, materials and every other bone/weight stay byte-identical.

    blender -b --factory-startup --python hinge_opt2_build.py -- --blend BASE --chain arm_chain.json --targets targets.json
        --out X/candidate.blend [--mode derived|fixed] [--label L]

The authored rule is hinge = unit(cross(elbow - shoulder, forward)). With S and W fixed, the triangle S-E-W has its normal
on that hinge exactly when E lies in the plane through S spanned by (W - S) and the forward direction F. `--mode derived`
projects E onto that plane (minimum move) and RE-DERIVES the hinge from the moved elbow by the same rule; the hinge VECTOR
therefore rotates by the plane-normal-to-old-hinge angle (reported). `--mode fixed` keeps the old hinge VECTOR and moves E
to the plane whose normal is closest to it: that cannot reach 0 (W is off the old hinge plane); the residual is reported.
"""
import json
import sys
from pathlib import Path

import numpy as np
import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hinge_common as C
from factory.limbs.arm_chain import distribute_chain
from factory.limbs.jointmove import distal_fraction

argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
src = Path(A["blend"]).resolve()
out = Path(A["out"]).resolve()
MODE = A.get("mode", "derived")
LABEL = A.get("label", "opt2-elbow-to-plane-" + MODE)
if out == src or "hinge-fix" not in out.as_posix():
    raise SystemExit("REFUSED: output must be a NEW file under builds/_work/arm-v4-lanes/hinge-fix/")
if out.exists():
    raise SystemExit("REFUSED: exists " + str(out))
out.parent.mkdir(parents=True, exist_ok=True)
chain = json.loads(Path(A["chain"]).read_text())
targets = json.loads(Path(A["targets"]).read_text())
SH_W, EL_W = targets["shoulder_blend_width_m"], targets["elbow_blend_width_m"]

bpy.ops.wm.open_mainfile(filepath=str(src), load_ui=False)
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
Aw = np.array(arm.matrix_world)
Ai = np.linalg.inv(Aw)
before = C.snapshot()
meshes = {o.name: o for o in bpy.data.objects if o.type == "MESH"}
body = meshes["Beeruz_Body"]
report = {"schema": "af-hinge-opt2-build/1", "label": LABEL, "mode": MODE,
          "source": {"path": src.as_posix(), "sha256": C.sha_file(src)}, "sides": {}}


def bw(name, tail=False):
    b = arm.data.bones[name]
    return (Aw @ np.append(np.array(b.tail_local if tail else b.head_local), 1.0))[:3]


landmarks = json.loads(Path(A["landmarks"]).read_text()) if "landmarks" in A else None
plans = {}
for side in ("Left", "Right"):
    S, E, W = bw(side + "UpperArm"), bw(side + "LowerArm"), bw(side + "Hand")
    h0 = C.unit(chain["sides"][side]["hinge_world"])
    F = np.array(targets["sides"][side]["flexion_direction_world"], float)
    F = F / np.linalg.norm(F)
    if MODE == "derived":
        m = C.unit(np.cross(W - S, F))
    else:
        cs = C.unit(W - S)
        m = C.unit(h0 - (h0 @ cs) * cs)
    if m @ h0 < 0:
        m = -m
    E2 = E - ((E - S) @ m) * m
    h2 = C.unit(np.cross(E2 - S, F))
    if h2 @ m < 0:
        h2 = -h2
    if MODE == "fixed":
        h2 = h0            # the record's hinge vector is kept; the triangle normal is m
    nn = np.cross(E2 - S, W - E2)
    chord = C.unit(W - S)
    plans[side] = dict(S=S, E=E, W=W, h0=h0, h=h2, E2=E2, F=F, m=m)
    r = {"S_mm": (S * 1000).tolist(), "W_mm": (W * 1000).tolist(), "E_before_mm": (E * 1000).tolist(), "E_after_mm": (E2 * 1000).tolist(),
         "elbow_move_mm": float(np.linalg.norm(E2 - E) * 1000), "elbow_move_vector_mm": ((E2 - E) * 1000).tolist(),
         "elbow_move_along_chord_mm": float((E2 - E) @ chord * 1000), "elbow_move_across_chord_mm": float(np.linalg.norm((E2 - E) - ((E2 - E) @ chord) * chord) * 1000),
         "elbow_move_along_hinge_mm": float((E2 - E) @ h0 * 1000),
         "hinge_before": h0.tolist(), "hinge_after": h2.tolist(), "hinge_vector_rotation_deg": C.ang(h0, h2),
         "triangle_normal_vs_hinge_deg_before": min(C.ang(np.cross(E - S, W - E), h0), C.ang(np.cross(E - S, W - E), -h0)),
         "triangle_normal_vs_own_hinge_deg_after": min(C.ang(nn, h2), C.ang(nn, -h2)),
         "triangle_normal_vs_OLD_hinge_deg_after": min(C.ang(nn, h0), C.ang(nn, -h0)),
         "upper_len_mm": [float(np.linalg.norm(E - S) * 1000), float(np.linalg.norm(E2 - S) * 1000)],
         "lower_len_mm": [float(np.linalg.norm(W - E) * 1000), float(np.linalg.norm(W - E2) * 1000)],
         "absolute_bind_deg": [C.ang(E - S, W - E), C.ang(E2 - S, W - E2)],
         "hinge_perp_upper_after": float(h2 @ C.unit(E2 - S)),
         "elbow_station_along_shoulder_wrist_chord_mm": [float((E - S) @ chord * 1000), float((E2 - S) @ chord * 1000)],
         "elbow_fraction_of_chord": [float((E - S) @ chord / np.linalg.norm(W - S)), float((E2 - S) @ chord / np.linalg.norm(W - S))]}
    if landmarks:
        lm = landmarks["sides"][side]
        st0 = r["elbow_station_along_shoulder_wrist_chord_mm"][0]
        r["visible_landmark_offsets_from_bone_elbow_mm_before"] = {k: v["offset_from_bone_elbow_mm"] for k, v in lm["landmarks"].items() if isinstance(v, dict) and "offset_from_bone_elbow_mm" in v}
        d_along = r["elbow_station_along_shoulder_wrist_chord_mm"][1] - st0
        r["visible_landmark_offsets_from_bone_elbow_mm_after_along_chord"] = {k: round(v - d_along, 2) for k, v in r["visible_landmark_offsets_from_bone_elbow_mm_before"].items()}
        r["visible_landmark_offset_note"] = "landmark stations are along the shoulder->wrist chord; the elbow moved %.2f mm along it and %.2f mm across it (across-chord motion is not a station change)" % (d_along, r["elbow_move_across_chord_mm"])
    report["sides"][side] = r
    if abs(r["hinge_perp_upper_after"]) > 1e-6 and MODE == "derived":
        raise SystemExit("REFUSED: hinge not perpendicular to the moved upper arm")

# ---------------------------------------------------------------- bones
for o in list(bpy.context.selected_objects):
    o.select_set(False)
bpy.context.view_layer.objects.active = arm
arm.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
eb = arm.data.edit_bones
for side, pl in plans.items():
    u, f = eb[side + "UpperArm"], eb[side + "LowerArm"]
    flag = f.use_connect
    f.use_connect = False
    e_local = Vector((Ai @ np.append(pl["E2"], 1.0))[:3].tolist())
    u.tail = e_local
    f.head = e_local
    local_h = Vector((Ai[:3, :3] @ pl["h"]).tolist())
    for b in (u, f):
        b.align_roll(local_h.cross((b.tail - b.head).normalized()))
        b["af_flexion_hinge_world"] = pl["h"].tolist()
    f.use_connect = flag
    if flag:
        assert float(np.abs(np.array(f.head) - np.array(u.tail)).max()) < 1e-6
    # the wrist must not have moved: LowerArm tail is the Hand head
    assert float(np.abs(np.array(f.tail) - np.array(eb[side + "Hand"].head)).max()) < 1e-6, "wrist moved"
bpy.ops.object.mode_set(mode="OBJECT")
bpy.context.view_layer.update()

# ---------------------------------------------------------------- weights (body only; the cuff is entirely LowerArm)
me = body.data
M = np.array(body.matrix_world)
pts = C.mesh_co(me) @ M[:3, :3].T + M[:3, 3]
names, old = C.weights(body)
new = old.copy()
repro = {}
for side, pl in plans.items():
    triplet = [side + "Shoulder", side + "UpperArm", side + "LowerArm"]
    cols = [names.index(n) for n in triplet]
    sign = 1 if side == "Left" else -1
    S, W = pl["S"], pl["W"]

    def solve(E):
        lower = C.unit(W - E)
        mask = ((pts - W) @ lower < -.02)

        def seg(start, end):
            v = end - start
            t = np.clip((pts - start) @ v / (v @ v), 0, 1)
            return np.linalg.norm(pts - (start + t[:, None] * v), axis=1)
        radial = np.minimum(seg(S, E), seg(E, W))
        support = (1 - distal_fraction(radial, .070, .110)) * distal_fraction(pts[:, 0] * sign, abs(S[0]) - .065, abs(S[0]) + .015)
        return distribute_chain(pts, old[:, cols], S, E, W, shoulder_width=SH_W, elbow_width=EL_W, only=mask, arm_support=support), mask
    w_old_rule, mask_o = solve(pl["E"])
    repro[side] = float(np.abs(w_old_rule - old[:, cols]).max())
    w_new, mask_n = solve(pl["E2"])
    new[:, cols] = w_new
    pl["cols"], pl["mask"] = cols, mask_n
report["rule_reproduces_approved_weights_max_abs_diff"] = repro
vg_changed = {}
for side, pl in plans.items():
    for j in pl["cols"]:
        ch = np.flatnonzero(np.abs(new[:, j] - old[:, j]) > 1e-9)
        g = body.vertex_groups[names[j]]
        for i in ch:
            g.add([int(i)], float(new[i, j]), "REPLACE")
        vg_changed[names[j]] = int(len(ch))
me.update()
bpy.context.view_layer.update()

# ---------------------------------------------------------------- proofs
after = C.snapshot()
d = C.diff(before, after)
report["bones_changed_matrix_max_abs"] = {k: float(v) for k, v in d["bones_changed"].items()}
problems = list(d["structure_problems"])
allowed_bones = {side + n for side in plans for n in ("UpperArm", "LowerArm")}
real = {k for k, v in d["bones_changed"].items() if v > 1e-5}   # edit-mode round trip leaves float32 noise <= 5e-7 on untouched bones
report["untouched_bone_matrix_noise_max"] = max([v for k, v in d["bones_changed"].items() if k not in allowed_bones] or [0.0])
if real - allowed_bones:
    problems.append("unscoped bones changed: %s" % sorted(real - allowed_bones))
if d["objects_moved"]:
    problems.append("objects moved")
allowed_groups = {side + n for side in plans for n in ("Shoulder", "UpperArm", "LowerArm")}
for n, m in d["meshes"].items():
    if len(m["vertices_moved"]) or any(len(v) for v in m["shape_key_vertices_moved"].values()):
        problems.append("mesh coordinates changed on " + n)
    if n != "Beeruz_Body" and len(m["weight_rows_changed"]):
        problems.append("weights changed on " + n)
    if n == "Beeruz_Body" and set(m["weight_groups_changed"]) - allowed_groups:
        problems.append("weight groups changed outside scope: %s" % sorted(set(m["weight_groups_changed"]) - allowed_groups))
names2, got = C.weights(body)
mass_move = float(np.abs(got.sum(axis=1) - old.sum(axis=1)).max())
if mass_move > 2e-7:
    problems.append("per-vertex weight mass moved %.2e" % mass_move)
if float(np.abs(got - new).max()) > 2e-6:
    problems.append("read-back weights differ from intended")
for side, pl in plans.items():
    cols = pl["cols"]
    tri_mass_move = float(np.abs(got[:, cols].sum(axis=1) - old[:, cols].sum(axis=1)).max())
    if tri_mass_move > 2e-7:
        problems.append("%s triplet mass moved %.2e" % (side, tri_mass_move))
ev = float(np.abs(C.evaluated_world(body) - pts).max() * 1000)
report["evaluated_rest_vs_stored_mm"] = ev
if ev > 5e-4:
    problems.append("evaluated rest surface moved by %.5f mm" % ev)
for side, pl in plans.items():
    S2, E2, W2 = bw(side + "UpperArm"), bw(side + "LowerArm"), bw(side + "Hand")
    r = report["sides"][side]
    r["check_S_moved_mm"] = float(np.linalg.norm(S2 - pl["S"]) * 1000)
    r["check_W_moved_mm"] = float(np.linalg.norm(W2 - pl["W"]) * 1000)
    r["check_E_error_mm"] = float(np.linalg.norm(E2 - pl["E2"]) * 1000)
    nn = np.cross(E2 - S2, W2 - E2)
    r["check_triangle_normal_vs_hinge_deg"] = min(C.ang(nn, pl["h"]), C.ang(nn, -pl["h"]))
    if r["check_S_moved_mm"] > 1e-4 or r["check_W_moved_mm"] > 1e-4 or r["check_E_error_mm"] > 1e-3:
        problems.append("%s S/W/E check failed" % side)
    dw = np.abs(got[:, pl["cols"]] - old[:, pl["cols"]])
    r["weights"] = {"vertices_changed_gt_1e-6": int((dw.max(axis=1) > 1e-6).sum()), "vertices_changed_gt_0.01": int((dw.max(axis=1) > 0.01).sum()),
                    "max_abs_change": float(dw.max()), "mean_abs_change_over_changed": float(dw[dw.max(axis=1) > 1e-6].max(axis=1).mean()) if (dw.max(axis=1) > 1e-6).any() else 0.0}
report["vertex_group_entries_rewritten"] = vg_changed
report["freeze_diff"] = C.summarize_diff(d)
report["freeze_problems"] = problems
if problems:
    print(json.dumps(report, indent=1, default=str))
    raise SystemExit("REFUSED: " + "; ".join(problems))
bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
report["output"] = {"path": out.as_posix(), "sha256": C.sha_file(out)}
from blender_scripts.authoring import stage_report as _stage_report
report["stage_report"] = str(_stage_report.write_stage_report(
    out, stage="arm hinge_opt2_build",
    extra={"script": "blender_scripts/authoring/arm/hinge_opt2_build.py",
           "kind": "hinge_fix_diagnostic_candidate", "approval": "UNAPPROVED_DIAGNOSTIC_CANDIDATE",
           "label": LABEL, "source": report["source"],
           "freeze_problems": report["freeze_problems"],
           "freeze_diff": json.loads(json.dumps(report["freeze_diff"], default=str)),
           "report": str(out) + ".report.json"}))
Path(str(out) + ".report.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
print("<<<OPT2_OK>>>", json.dumps({s: {k: report["sides"][s][k] for k in ("elbow_move_mm", "hinge_vector_rotation_deg", "check_triangle_normal_vs_hinge_deg", "triangle_normal_vs_OLD_hinge_deg_after")} for s in plans}), report["output"], "repro", repro)
