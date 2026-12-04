"""OPT-1 'coplanar forearm': rotate the forearm chain (LowerArm, Hand, digits + everything skinned to them) about the
elbow so shoulder-elbow-wrist becomes coplanar with the AUTHORED hinge plane. Shoulder and elbow do not move.

    blender -b --factory-startup --python hinge_opt1_build.py -- --blend BASE --chain arm_chain.json --out X/candidate.blend [--label L]

Rotation (per side): axis n through the ELBOW, n = unit((W-E) x (W'-E)), where W' = E + the in-plane projection of (W-E)
onto the plane perpendicular to the authored hinge h, rescaled to |W-E|. n lies in the hinge plane and is perpendicular to the
forearm; the angle is the out-of-plane (carrying) angle asin(((W-E).h)/|W-E|). This is the SMALLEST rotation that makes the
triangle coplanar (a rotation about the upper-arm axis would need ~42 deg to do the same).

Mesh: v' = v + w_sub(v) * (R(v-E)+E - v), w_sub = share of the vertex's deform weight in {LowerArm, Hand, digits} of that side
(exactly linear-blend skinning of the neutral surface with the forearm subtree posed by R). Weights are NOT touched.
Shape keys receive the same delta at the same vertices (their relative shapes are unchanged).
Bones: the LowerArm subtree is transformed rigidly by R; LowerArm is then re-rolled to the authored hinge as the authoring
stage does. Refuses to save unless everything outside that set is byte-identical.
"""
import json
import sys
from pathlib import Path

import numpy as np
import bpy
from mathutils import Matrix, Vector, kdtree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hinge_common as C

argv = sys.argv[sys.argv.index("--") + 1:]
A = {argv[i][2:]: argv[i + 1] for i in range(0, len(argv) - 1, 2)}
src = Path(A["blend"]).resolve()
out = Path(A["out"]).resolve()
LABEL = A.get("label", "opt1-coplanar-forearm")
if out == src or "hinge-fix" not in out.as_posix():
    raise SystemExit("REFUSED: output must be a NEW file under builds/_work/arm-v4-lanes/hinge-fix/")
if out.exists():
    raise SystemExit("REFUSED: exists " + str(out))
out.parent.mkdir(parents=True, exist_ok=True)
chain = json.loads(Path(A["chain"]).read_text())
sha_src = C.sha_file(src)

bpy.ops.wm.open_mainfile(filepath=str(src), load_ui=False)
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
Aw = np.array(arm.matrix_world)
Ai = np.linalg.inv(Aw)
before = C.snapshot()
meshes = {o.name: o for o in bpy.data.objects if o.type == "MESH"}
targets = ["Beeruz_Body", "LeftForearmCuff", "RightForearmCuff"]
report = {"schema": "af-hinge-opt1-build/1", "label": LABEL, "source": {"path": src.as_posix(), "sha256": sha_src}, "sides": {}}


def bw(name, tail=False):
    b = arm.data.bones[name]
    return (Aw @ np.append(np.array(b.tail_local if tail else b.head_local), 1.0))[:3]


plans = {}
for side in ("Left", "Right"):
    S, E, W = bw(side + "UpperArm"), bw(side + "LowerArm"), bw(side + "Hand")
    h = C.unit(chain["sides"][side]["hinge_world"])
    F = np.array([0, -1.0, 0])
    assert abs(h @ C.unit(E - S)) < 1e-6 and C.ang(h, np.cross(C.unit(E - S), F)) < 1e-4, "hinge is not the authored rule at this elbow"
    d = W - E
    L = np.linalg.norm(d)
    p = d - (d @ h) * h
    Wn = E + p / np.linalg.norm(p) * L
    n = C.unit(np.cross(d, Wn - E))
    theta = C.ang(d, Wn - E)
    R = C.rodrigues(n, theta)
    assert np.allclose(R @ d, Wn - E, atol=1e-9), "rotation sign"
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = E - R @ E
    names = C.side_bones(arm, side)
    plans[side] = dict(S=S, E=E, W=W, h=h, n=n, theta=theta, R=R, T=T, Wn=Wn, names=names)
    nn0 = np.cross(E - S, W - E)
    report["sides"][side] = {
        "S_mm": (S * 1000).tolist(), "E_mm": (E * 1000).tolist(), "W_before_mm": (W * 1000).tolist(),
        "W_after_mm": (Wn * 1000).tolist(), "wrist_move_mm": float(np.linalg.norm(Wn - W) * 1000), "rotation_deg": float(theta),
        "rotation_axis_world": n.tolist(), "axis_dot_hinge": float(n @ h), "axis_dot_forearm": float(n @ C.unit(d)),
        "out_of_plane_before_mm": float(d @ h * 1000), "forearm_length_mm": float(L * 1000),
        "triangle_normal_vs_hinge_deg_before": min(C.ang(nn0, h), C.ang(nn0, -h)),
        "absolute_bind_deg_before": C.ang(E - S, W - E), "absolute_bind_deg_after": C.ang(E - S, Wn - E),
        "subtree_bones": names}

# ---------------------------------------------------------------- mesh
zone = {}
bonenames = {b.name for b in arm.data.bones}
for name in targets:
    ob = meshes[name]
    me = ob.data
    M = np.array(ob.matrix_world)
    Mi = np.linalg.inv(M)
    gn, W = C.weights(ob)
    deform_cols = [j for j, g in enumerate(gn) if g in bonenames]
    tot = W[:, deform_cols].sum(axis=1)
    p_world = C.mesh_co(me) @ M[:3, :3].T + M[:3, 3]
    new = p_world.copy()
    wsub_all = {}
    for side, pl in plans.items():
        cols = [gn.index(n) for n in pl["names"] if n in gn]
        ws = np.where(tot > 1e-9, W[:, cols].sum(axis=1) / np.maximum(tot, 1e-12), 0.0)
        wsub_all[side] = ws
        rot = (p_world - pl["E"]) @ pl["R"].T + pl["E"]
        new += ws[:, None] * (rot - p_world)
    zone[name] = wsub_all
    delta_local = (new - p_world) @ Mi[:3, :3].T
    moved = np.flatnonzero(np.abs(delta_local).max(axis=1) > 0)
    co = C.mesh_co(me) + delta_local
    me.vertices.foreach_set("co", co.ravel())
    if me.shape_keys:
        for kb in me.shape_keys.key_blocks:
            a = np.empty(len(me.vertices) * 3)
            kb.data.foreach_get("co", a)
            kb.data.foreach_set("co", (a.reshape(-1, 3) + delta_local).ravel())
    me.update()
    report.setdefault("mesh_edit", {})[name] = {
        "vertices_with_nonzero_share": int(len(moved)),
        "full_rotation_vertices": {s: int((w > 0.999).sum()) for s, w in wsub_all.items()},
        "partial_vertices": {s: int(((w > 0) & (w <= 0.999)).sum()) for s, w in wsub_all.items()}}

# ------------------------------------------------------------------ bones
for o in list(bpy.context.selected_objects):
    o.select_set(False)
bpy.context.view_layer.objects.active = arm
arm.select_set(True)
bpy.ops.object.mode_set(mode="EDIT")
eb = arm.data.edit_bones
for side, pl in plans.items():
    flags = {n: eb[n].use_connect for n in pl["names"]}
    for n in pl["names"]:
        eb[n].use_connect = False
    Tl = Matrix((Ai @ pl["T"] @ Aw).tolist())
    z_before = np.array(eb[side + "LowerArm"].z_axis)
    for n in pl["names"]:
        eb[n].matrix = Tl @ eb[n].matrix
    z_rigid = np.array(eb[side + "LowerArm"].z_axis)
    lower = eb[side + "LowerArm"]
    local_h = Vector((Ai[:3, :3] @ pl["h"]).tolist())
    lower.align_roll(local_h.cross((lower.tail - lower.head).normalized()))
    z_aligned = np.array(lower.z_axis)
    report["sides"][side]["lowerarm_roll_realign_deg_vs_rigid"] = C.ang(z_rigid, z_aligned)
    report["sides"][side]["lowerarm_roll_realign_deg_vs_before"] = C.ang(z_before, z_aligned)
    for n in pl["names"]:
        if eb[n].parent is not None and flags[n]:
            gap = float(np.abs(np.array(eb[n].head) - np.array(eb[n].parent.tail)).max())
            assert gap < 1e-6, "connected bone %s head/parent tail gap %g" % (n, gap)
            eb[n].use_connect = True
bpy.ops.object.mode_set(mode="OBJECT")
bpy.context.view_layer.update()

# ------------------------------------------------------------------ proofs
after = C.snapshot()
d = C.diff(before, after)
allowed_bones = {n for pl in plans.values() for n in pl["names"]}
problems = list(d["structure_problems"])
if set(d["bones_changed"]) - allowed_bones:
    problems.append("unscoped bones changed: %s" % sorted(set(d["bones_changed"]) - allowed_bones))
if d["objects_moved"]:
    problems.append("objects moved: %s" % d["objects_moved"])
for n, m in d["meshes"].items():
    if n not in targets:
        if len(m["vertices_moved"]) or len(m["weight_rows_changed"]) or any(len(v) for v in m["shape_key_vertices_moved"].values()):
            problems.append("out-of-scope mesh changed: " + n)
        continue
    if len(m["weight_rows_changed"]):
        problems.append("weights changed on " + n)
    exp = np.flatnonzero(np.maximum(zone[n]["Left"], zone[n]["Right"]) > 0)
    if set(m["vertices_moved"].tolist()) - set(exp.tolist()):
        problems.append("vertices moved outside the forearm-weighted set on " + n)
    for k, v in m["shape_key_vertices_moved"].items():
        if set(v.tolist()) != set(m["vertices_moved"].tolist()):
            problems.append("shape key %s moved a different vertex set on %s" % (k, n))
ev_err = {}
for name in targets:
    ob = meshes[name]
    M = np.array(ob.matrix_world)
    stored = C.mesh_co(ob.data) @ M[:3, :3].T + M[:3, 3]
    ev_err[name] = float(np.abs(C.evaluated_world(ob) - stored).max() * 1000)
    if ev_err[name] > 5e-4:
        problems.append("evaluated rest surface differs from stored coordinates on %s by %.5f mm" % (name, ev_err[name]))
report["evaluated_vs_stored_rest_mm"] = ev_err
for side, pl in plans.items():
    S2, E2, W2 = bw(side + "UpperArm"), bw(side + "LowerArm"), bw(side + "Hand")
    r = report["sides"][side]
    r["S_moved_mm"] = float(np.linalg.norm(S2 - pl["S"]) * 1000)
    r["E_moved_mm"] = float(np.linalg.norm(E2 - pl["E"]) * 1000)
    r["W_after_check_mm"] = (W2 * 1000).tolist()
    r["W_error_vs_plan_mm"] = float(np.linalg.norm(W2 - pl["Wn"]) * 1000)
    nn = np.cross(E2 - S2, W2 - E2)
    r["triangle_normal_vs_hinge_deg_after"] = min(C.ang(nn, pl["h"]), C.ang(nn, -pl["h"]))
    r["triangle_normal_signed_dot_hinge_after"] = float(C.unit(nn) @ pl["h"])
    r["out_of_plane_after_mm"] = float((W2 - E2) @ pl["h"] * 1000)
    r["forearm_length_after_mm"] = float(np.linalg.norm(W2 - E2) * 1000)
    r["upper_length_after_mm"] = float(np.linalg.norm(E2 - S2) * 1000)
    if r["S_moved_mm"] > 1e-4 or r["E_moved_mm"] > 1e-4:
        problems.append("shoulder/elbow moved")
    if r["triangle_normal_vs_hinge_deg_after"] > 0.01:
        problems.append("%s triangle normal not on the hinge: %.4f" % (side, r["triangle_normal_vs_hinge_deg_after"]))
    if r["W_error_vs_plan_mm"] > 1e-3:
        problems.append("%s wrist not at plan" % side)

# strain / clearance in the neutral surface
body = meshes["Beeruz_Body"]
me = body.data
co_b = before["objects"]["Beeruz_Body"]["co"]
co_a = C.mesh_co(me)
edges = np.array([e.vertices[:] for e in me.edges])
lb = np.linalg.norm(co_b[edges[:, 0]] - co_b[edges[:, 1]], axis=1)
la = np.linalg.norm(co_a[edges[:, 0]] - co_a[edges[:, 1]], axis=1)
mov = np.abs(co_a - co_b).max(axis=1) > 0
touch = mov[edges[:, 0]] | mov[edges[:, 1]]
ratio = la[touch] / np.maximum(lb[touch], 1e-9)
me.calc_loop_triangles()
tri = np.array([t.vertices[:] for t in me.loop_triangles])


def area(co):
    return 0.5 * np.linalg.norm(np.cross(co[tri[:, 1]] - co[tri[:, 0]], co[tri[:, 2]] - co[tri[:, 0]]), axis=1)


ab, aa = area(co_b), area(co_a)
tt = mov[tri].any(axis=1)
ar = aa[tt] / np.maximum(ab[tt], 1e-12)
report["surface_strain"] = {"edges_touching_moved_vertices": int(touch.sum()), "edge_length_ratio_min": float(ratio.min()),
                            "edge_length_ratio_max": float(ratio.max()), "triangle_area_ratio_min": float(ar.min()),
                            "triangle_area_ratio_max": float(ar.max()), "moved_vertices": int(mov.sum())}
gn, Wb = C.weights(body)
arm_cols = [j for j, n in enumerate(gn) if any(t in n for t in ("Shoulder", "UpperArm", "LowerArm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little"))]
armless = np.flatnonzero(Wb[:, arm_cols].sum(axis=1) < 1e-9)


def min_clear(co, idx_from):
    kd = kdtree.KDTree(len(armless))
    for k, i in enumerate(armless):
        kd.insert(Vector(co[i].tolist()), k)
    kd.balance()
    best = 1e9
    for i in idx_from:
        _, _, dd = kd.find(Vector(co[i].tolist()))
        best = min(best, dd)
    return best * 1000


sub_moved = np.flatnonzero(mov)
report["clearance_to_armless_body_mm"] = {"before": min_clear(co_b, sub_moved), "after": min_clear(co_a, sub_moved)}
prof = {}
for side, pl in plans.items():
    fd = C.unit(pl["W"] - pl["E"])
    st = (co_b - pl["E"]) @ fd * 1000
    dm = np.linalg.norm(co_a - co_b, axis=1) * 1000
    rad = np.linalg.norm((co_b - pl["E"]) - np.outer((co_b - pl["E"]) @ fd, fd), axis=1)
    sel_side = (co_b[:, 0] > 0) == (side == "Left")
    rows = {}
    for s0 in (-60, -30, 0, 27, 60, 100, 200, 300):
        m = sel_side & (np.abs(st - s0) < 6) & (rad < 0.15)
        rows[str(s0)] = round(float(dm[m].mean()), 3) if m.any() else None
    prof[side] = rows
report["surface_displacement_mm_by_station_from_elbow_along_forearm"] = prof
report["freeze_diff"] = C.summarize_diff(d)
report["freeze_problems"] = problems
if problems:
    print(json.dumps(report, indent=1, default=str))
    raise SystemExit("REFUSED: " + "; ".join(problems))
bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
report["output"] = {"path": out.as_posix(), "sha256": C.sha_file(out)}
from blender_scripts.authoring import stage_report as _stage_report
report["stage_report"] = str(_stage_report.write_stage_report(
    out, stage="arm hinge_opt1_build",
    extra={"script": "blender_scripts/authoring/arm/hinge_opt1_build.py",
           "kind": "hinge_fix_diagnostic_candidate", "approval": "UNAPPROVED_DIAGNOSTIC_CANDIDATE",
           "label": LABEL, "source": report["source"],
           "freeze_problems": report["freeze_problems"],
           "freeze_diff": json.loads(json.dumps(report["freeze_diff"], default=str)),
           "report": str(out) + ".report.json"}))
Path(str(out) + ".report.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8", newline="\n")
print("<<<OPT1_OK>>>", json.dumps({s: {k: report["sides"][s][k] for k in ("rotation_deg", "wrist_move_mm", "triangle_normal_vs_hinge_deg_after", "out_of_plane_after_mm")} for s in plans}), report["output"])
