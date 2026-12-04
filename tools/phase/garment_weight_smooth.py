"""Blender writer: SMOOTH the skin weights of a garment piece in a region (around a garment's tail opening) so adjacent vertices blend the same bones, and save a NEW .blend.  Avatar-agnostic; a successor tool.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/garment_weight_smooth.py -- spec.json
spec = {blend, out_blend, report, garment (Lord_Z_Garments), body (Lord_Z_Base_Body), centre_world: [x,y,z], radius_m (0.09), core_m (0.05: full strength inside, falling to zero at radius_m),
        iterations (4), lam (0.5), max_bones (4), min_weight (0.005), only_component_of_nearest (true: the weights of the connected piece nearest the centre only)}

WHY.  Around the tail opening the trousers' weights differ by 0.1-0.2 in a bone (LeftUpperLeg 0.21 vs 0.35, Tail1 0.50 vs 0.12) between vertices 13-25 mm apart.  Linear blend skinning turns such a jump into relative motion of the two vertices: measured in the Unity
crouch pass, 15% of the rest area within 9 cm of the opening is stretched past 2x and 57% past 1.5x (opening_motion_metrics.py).  Neither correctives (2-6 mm, edge ratios 0.94-1.10) nor the rest shape cause it.  Smoothing the weights across the cloth graph removes the jump
without moving a single vertex: the REST POSE, every shape key and the body are bit-identical, so nothing about the opening's rest look or the toggles changes; only how it follows the bones.  The pass is a Laplacian on the weight vectors with a smooth fall-off to zero at `radius_m`
(so the region joins its surroundings), then each row is limited to `max_bones` bones and renormalised to 1.  Vertices outside the radius keep their weights bit for bit.  The report gives the weight-gradient (sum over bones of |w_a - w_b| per mm of edge) before and after and the largest single weight change."""
import json
import os
import sys

import bmesh
import bpy
import numpy as np

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
gar = bpy.data.objects[spec.get("garment", "Lord_Z_Garments")]
body = bpy.data.objects[spec.get("body", "Lord_Z_Base_Body")]
me = gar.data
KB = me.shape_keys.key_blocks
n = len(me.vertices)
mw = np.array(gar.matrix_world)
keys_before = {k.name: np.array([q.co[:] for q in k.data], np.float32) for k in KB}
basis_w = (np.c_[keys_before[KB[0].name].astype(np.float64), np.ones(n)] @ mw.T)[:, :3]
body_before = np.array([v.co[:] for v in body.data.vertices], np.float32)
G = len(gar.vertex_groups)
W0 = np.zeros((n, G), np.float64)
for v in me.vertices:
    for g in v.groups:
        W0[v.index, g.group] = g.weight
centre = np.array(spec["centre_world"], float)
radius, core = float(spec.get("radius_m", 0.09)), float(spec.get("core_m", 0.05))
d = np.linalg.norm(basis_w - centre, axis=1)
strength = np.clip((radius - d) / max(radius - core, 1e-9), 0.0, 1.0)
nbrs = [[] for _ in range(n)]
for e in me.edges:
    a, b = e.vertices
    nbrs[a].append(b)
    nbrs[b].append(a)
if spec.get("only_component_of_nearest", True):
    start = int(np.argmin(d))
    comp, st = set(), [start]
    while st:
        v = st.pop()
        if v in comp:
            continue
        comp.add(v)
        st.extend(nbrs[v])
    inc = np.zeros(n, bool)
    inc[list(comp)] = True
    strength = strength * inc
active = np.where(strength > 0)[0]
lam, iters = float(spec.get("lam", 0.5)), int(spec.get("iterations", 4))
W = W0.copy()
for _ in range(iters):
    Wn = W.copy()
    for i in active:
        if nbrs[i]:
            Wn[i] = W[i] + lam * strength[i] * (W[nbrs[i]].mean(axis=0) - W[i])
    W = Wn
# limit to max_bones and renormalise
mb, mn = int(spec.get("max_bones", 4)), float(spec.get("min_weight", 0.005))
for i in active:
    row = W[i]
    keep = np.argsort(-row)[:mb]
    r2 = np.zeros(G)
    r2[keep] = row[keep]
    r2[r2 < mn] = 0.0
    s = r2.sum()
    W[i] = r2 / s if s > 0 else W0[i]
E = np.array([[e.vertices[0], e.vertices[1]] for e in me.edges])
inr = (strength[E[:, 0]] > 0) & (strength[E[:, 1]] > 0)
el = np.maximum(np.linalg.norm(basis_w[E[:, 0]] - basis_w[E[:, 1]], axis=1) * 1000, 1e-6)


def gradient(Wm):
    g = np.abs(Wm[E[inr, 0]] - Wm[E[inr, 1]]).sum(axis=1) / el[inr]
    return float(g.mean()), float(np.percentile(g, 99)), float(g.max())


gb, ga = gradient(W0), gradient(W)
# write back only the active vertices
for i in active:
    for g in range(G):
        if W0[i, g] != W[i, g]:
            if W[i, g] > 0:
                gar.vertex_groups[g].add([int(i)], float(W[i, g]), "REPLACE")
            else:
                gar.vertex_groups[g].remove([int(i)])
me.update()
# --- verification
for k in KB:
    if not np.array_equal(np.array([q.co[:] for q in k.data], np.float32), keys_before[k.name]):
        raise SystemExit("REFUSED: key %s changed" % k.name)
if not np.array_equal(np.array([v.co[:] for v in body.data.vertices], np.float32), body_before):
    raise SystemExit("REFUSED: the body changed")
W1 = np.zeros((n, G))
for v in me.vertices:
    for g in v.groups:
        W1[v.index, g.group] = g.weight
outside = np.setdiff1d(np.arange(n), active)
if not np.allclose(W1[outside], W0[outside], atol=0, rtol=0):
    raise SystemExit("REFUSED: weights outside the region changed")
if not np.allclose(W1[active], W[active], atol=1e-5):
    raise SystemExit("REFUSED: write-back mismatch")
names = [g.name for g in gar.vertex_groups]
rep = {"active_vertices": int(len(active)), "iterations": iters, "lam": lam, "radius_m": radius, "core_m": core,
       "weight_gradient_per_mm_mean_p99_max_before": [round(x, 5) for x in gb], "weight_gradient_per_mm_mean_p99_max_after": [round(x, 5) for x in ga],
       "max_single_weight_change": round(float(np.abs(W1 - W0).max()), 4), "mean_abs_weight_change_active": round(float(np.abs(W1[active] - W0[active]).sum(axis=1).mean()), 4),
       "max_row_sum_error": round(float(np.abs(W1[active].sum(axis=1) - 1).max()), 6),
       "bones_touched": sorted(names[g] for g in range(G) if np.abs(W1[:, g] - W0[:, g]).max() > 0),
       "rest_pose_keys_and_body_bit_identical": True, "weights_outside_region_bit_identical": True}
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"])
json.dump(rep, open(spec["report"], "w"), indent=1)
print("WEIGHT SMOOTH OK", json.dumps(rep)[:600])
