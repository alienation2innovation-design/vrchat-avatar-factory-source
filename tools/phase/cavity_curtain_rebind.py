"""Blender writer: REBIND the existing mouth curtain panels (added by cavity_curtain.py) to the mouth's own
deformation, so each panel sits at its designed open-mouth coverage position in the open visemes and rides
INSIDE the closed mouth at neutral and the closed keys.  Positions only (Basis and every shape key row of the
declared panel vertices); topology, UVs, weights, materials, loop normals and every other vertex bit-identical
(profile region_rekey: topology_preserving plus declared-region key-membership change, region = the panel vertices).  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/cavity_curtain_rebind.py -- spec.json
spec = {blend, out_blend, report, object, panel_vertices: [[lo, hi], ...] (inclusive index ranges of the
        appended panel vertices), open_key (vrc.v_aa: the key whose frame the panels were designed in),
        openness_floor (0.35: anchor motion below this fraction of the open-key span keeps the panels fully
        collapsed), always_collapsed_ranges ([[lo, hi], ...]: panel vertices kept collapsed onto their anchors
        in EVERY key - for panels whose open-frame design position is itself visible below the open lip line),
        anchor_min_move_m (0.002: anchors are body vertices this key moves at least this far), anchors_k (4),
        min_clearance_mm (1.0), derivation}

WHY (Gary's regression, 2026-10-31).  cavity_curtain placed the panels at their OPEN-MOUTH cavity coordinates
and left them STATIC in every key: at neutral the jaw is closed, so the panels stood outside the chin as
black blocks on the neck (z3s..z3w neutral_face captures; Codex traced it).  The writer's unsigned
nearest-surface clearance could not catch it: one millimetre OUTSIDE the chin passes the same test as one
millimetre inside the cavity.  Translation alone cannot fix it either (measured on the d2 dry-run): rigid
panels sized for the OPEN cavity cannot fit inside the CLOSED mouth's thin pocket at any offset.  The rebind
therefore keys each panel vertex to its K nearest mouth-moving body vertices (inverse-distance weights,
matched in the OPEN-KEY frame) and scales the panel by the key's measured OPENNESS:

    position(key) = A(key) + openness(key) * (design_pos - A(open_key))
    A(key)        = sum_i w_i * anchor_i(key)
    openness(key) = shaped(clamp(mean_i ||anchor_i(key) - anchor_i(Basis)|| / ||anchor_i(open) - anchor_i(Basis)||))
    shaped(o)     = clamp((o - openness_floor) / (1 - openness_floor))   # pressed-lip visemes (PP/FF/TH/DD/kk/CH)
                                                                         # move the anchors a little; below the
                                                                         # floor the panels stay fully collapsed

At the open key that is EXACTLY the designed coverage; at Basis and the closed visemes the panels collapse
onto their anchors' weighted interior position - a sliver inside the closed mouth pocket, invisible; at
partially open visemes they grow proportionally into the aperture.  tools/phase/curtain_visibility_check.py
is the mandated screen for this exact failure: full-face renders at neutral + every viseme from front, both
three-quarters and side, panels present vs removed, with ZERO out-of-mouth pixel difference required."""
import json
import os
import sys

import bpy
import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _REPO)
from tools.phase import writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
open_key = spec.get("open_key", "vrc.v_aa")
if open_key not in KB:
    raise SystemExit("REFUSED: no shape key %s" % open_key)
K = int(spec.get("anchors_k", 4))
min_move = float(spec.get("anchor_min_move_m", 0.002))
clearance = float(spec.get("min_clearance_mm", 1.0)) / 1000.0

panel_idx = []
for lo, hi in spec["panel_vertices"]:
    panel_idx.extend(range(int(lo), int(hi) + 1))
panel_idx = sorted(set(panel_idx))
always_c = set()
for lo, hi in spec.get("always_collapsed_ranges", []):
    always_c.update(range(int(lo), int(hi) + 1))
if not always_c <= set(panel_idx):
    raise SystemExit("REFUSED: always_collapsed_ranges outside panel_vertices")
collapse_mask = np.array([1.0 if v in always_c else 0.0 for v in panel_idx])
n = len(me.vertices)
if not panel_idx or panel_idx[-1] >= n:
    raise SystemExit("REFUSED: panel vertex range outside the mesh (%d vertices)" % n)
panel_set = set(panel_idx)
# sanity: the declared panels must be the APPENDED curtain geometry - quads only, body material, no shape-key
# deltas of their own yet beyond static placement (all keys equal to Basis)
keys = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in KB}
basis = keys[KB[0].name]
all_collapsed = always_c >= set(panel_idx)
if not all_collapsed:
    for kname, P in keys.items():
        if not np.allclose(P[panel_idx], basis[panel_idx], atol=1e-7):
            raise SystemExit("REFUSED: declared panel vertices already carry key deltas in %s: not the static curtain this writer rebinds (re-rebinding is only allowed when every panel is in always_collapsed_ranges - the design frame is then irrelevant)" % kname)

# anchors: body vertices the open key moves (the band/jaw interior that defines the cavity), excluding panels
moved = np.linalg.norm(keys[open_key] - basis, axis=1) >= min_move
moved[panel_idx] = False
anchor_pool = np.flatnonzero(moved)
if len(anchor_pool) < K * 3:
    raise SystemExit("REFUSED: only %d anchor candidates move >= %.1f mm in %s" % (len(anchor_pool), min_move * 1000, open_key))
A_open = keys[open_key][anchor_pool]
design = (keys[open_key] if all_collapsed else basis)[panel_idx]   # static curtain: Basis IS the open-frame design; collapse-all re-rebind: openness is zero everywhere, so the design frame is moot
d2 = np.linalg.norm(A_open[None, :, :] - design[:, None, :], axis=2)
nearest = np.argsort(d2, axis=1)[:, :K]
w = 1.0 / np.maximum(np.take_along_axis(d2, nearest, axis=1), 1e-6)
w = w / w.sum(axis=1, keepdims=True)
anchor_ids = anchor_pool[nearest]                             # (P, K) body vertex indices

order_names = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order_names)

# per-key positions + clearance check BEFORE writing
tri_all = []
for pl in me.polygons:
    if all(v in panel_set for v in pl.vertices):
        continue
    vs = list(pl.vertices)
    for j in range(1, len(vs) - 1):
        tri_all.append([vs[0], vs[j], vs[j + 1]])
from mathutils import Vector
from mathutils.bvhtree import BVHTree
rep = {"panel_vertices": len(panel_idx), "anchors_k": K, "anchor_pool": int(len(anchor_pool)), "keys": {}}
new_pos = {}
problems = []
A_open_w = (w[:, :, None] * keys[open_key][anchor_ids.ravel()].reshape(len(panel_idx), K, 3)).sum(axis=1)
bury = float(spec.get("collapse_bury_mm", 2.5)) / 1000.0        # collapsed slivers sit ON the band interior; AA sampling can win single silhouette pixels - pull them this far toward the cavity so they are properly buried
span = np.linalg.norm((keys[open_key] - basis)[anchor_ids.ravel()].reshape(len(panel_idx), K, 3), axis=2)
for kname, P in keys.items():
    A_k = (w[:, :, None] * P[anchor_ids.ravel()].reshape(len(panel_idx), K, 3)).sum(axis=1)
    move = np.linalg.norm((P - basis)[anchor_ids.ravel()].reshape(len(panel_idx), K, 3), axis=2)
    o_raw = np.clip((w * (move / np.maximum(span, 1e-9))).sum(axis=1), 0.0, 1.0)
    o_lo = float(spec.get("openness_floor", 0.35))
    o = np.clip((o_raw - o_lo) / max(1.0 - o_lo, 1e-9), 0.0, 1.0)
    o = (o * (1.0 - collapse_mask))[:, None]                      # always-collapsed panels stay on their anchors in every key
    C_k = P[anchor_pool].mean(axis=0)[None, :]
    pull = C_k - A_k
    pull = pull / np.maximum(np.linalg.norm(pull, axis=1, keepdims=True), 1e-9) * bury
    pos = A_k + (1.0 - o) * pull + o * (design - A_open_w)
    new_pos[kname] = pos
    bvh = BVHTree.FromPolygons([Vector(x) for x in P], tri_all, all_triangles=True)
    dmin, worst = 1.0, None
    for j, q in enumerate(pos):
        hit = bvh.find_nearest(Vector(q))
        d = hit[3] if hit[0] is not None else 1.0
        if d < dmin:
            dmin, worst = d, int(j)
    rep["keys"][kname] = {"min_clearance_mm": round(dmin * 1000, 2), "max_move_from_design_mm": round(float(np.linalg.norm(pos - design, axis=1).max()) * 1000, 1)}
    if dmin < clearance:
        problems.append("%s: %.2f mm" % (kname, dmin * 1000))
keyed = collapse_mask < 0.5
if not np.allclose(new_pos[open_key][keyed], design[keyed], atol=1e-9):
    problems.append("open-key positions of the keyed panels deviate from the design (internal error)")
if problems:
    json.dump(dict(rep, refused=problems), open(spec["report"], "w"), indent=1)
    raise SystemExit("REFUSED: clearance under floor in %d keys: %s" % (len(problems), "; ".join(problems[:5])))

for kname, pos in new_pos.items():
    kb = KB[kname]
    for j, vi in enumerate(panel_idx):
        kb.data[vi].co = Vector(pos[j])
bas = new_pos[KB[0].name]
for j, vi in enumerate(panel_idx):
    me.vertices[vi].co = Vector(bas[j])
me.update()
after = WI.extract_from_bpy(*order_names)
res = WI.verify("region_rekey", before, after, region=panel_idx, expected_blocks=len(KB))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
rep["invariants"] = WI.report_block(res)
json.dump(rep, open(spec["report"], "w"), indent=1)
print("CURTAIN REBIND OK", json.dumps({k: v for k, v in rep.items() if k not in ("invariants", "keys")}))
