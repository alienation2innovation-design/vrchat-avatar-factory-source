"""Blender writer: roll the lip rim INWARD in the open visemes so the painted dark lip band faces the mouth
interior instead of the camera, and the visible rim thins to the character's lip line.  Modifies ONLY the
declared open keys' displacements of the declared ring and first-band-row vertices; the Basis, every closed
key, the aperture amplitude (the ring's opening gap), teeth, tongue, weights, UVs, topology and every other
vertex are bit-identical (profile topology_preserving, region = the declared vertices).  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/lip_roll_tuck.py -- spec.json
spec = {blend, out_blend, report, object, ring_verts [...], row1_verts [...], keys [vrc.v_aa, ...],
        roll_ring_mm (4.5), roll_row1_mm (2.0), mid_z (the mouth mid-plane height, metres), derivation}

WHY (Gary's rejection, 2026-10-31).  The traced lip line (texture+surface: 114 band faces, the 56-vertex
aperture ring, corners at x = +/-24.4 mm) shows the ring OPENS CORRECTLY - full width held, corners anchored,
natural taper - yet the capture reads as an angular black-rimmed oval alien to the face.  The mechanism: at
rest the dark paint hides inside the closed slit (the neutral muzzle shows almost no lip colouring); in the
open visemes the band's painted surface ROTATES OUTWARD into view, framing the aperture with a thick black
ring whose folded outer silhouette supplies the angular corners.  The roll sends each rim vertex INWARD
(toward the cavity, +y in this head's frame) and toward the mouth mid-plane, scaled by that vertex's own
opening displacement in that key, so: closed visemes change nothing, partial openings roll partially, the
aperture gap itself is preserved (the roll is along the view axis, not the opening axis), and the dark paint
returns to facing the interior.  The screen is matched whole-face renders at partial and full openings."""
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
ring = [int(v) for v in spec["ring_verts"]]
row1 = [int(v) for v in spec["row1_verts"]]
keys = list(spec.get("keys") or ["vrc.v_aa", "vrc.v_E", "vrc.v_ih", "vrc.v_oh", "vrc.v_ou"])
for k in keys:
    if k not in KB:
        raise SystemExit("REFUSED: no shape key %s" % k)
roll_ring = float(spec.get("roll_ring_mm", 4.5)) / 1000.0
roll_row1 = float(spec.get("roll_row1_mm", 2.0)) / 1000.0
mid_z = float(spec["mid_z"])
region = sorted(set(ring) | set(row1))
basis = np.array([q.co[:] for q in KB[0].data], np.float64)

order_names = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order_names)

rep = {"ring": len(ring), "row1": len(row1), "keys": {}}
for kname in keys:
    kb = KB[kname]
    P = np.array([q.co[:] for q in kb.data], np.float64)
    disp = np.linalg.norm(P - basis, axis=1)
    ref = max(float(np.percentile(disp[ring], 90)), 1e-6)         # the key's own opening scale: closed keys -> ~0 -> no roll
    moved = 0
    for verts, depth in ((ring, roll_ring), (row1, roll_row1)):
        for v in verts:
            w = min(disp[v] / ref, 1.0)
            if w <= 1e-3:
                continue                                           # a vertex this key does not open stays untouched (moved sets preserved)
            p = P[v]
            inward = np.array([0.0, 1.0, 0.0])                     # toward the cavity (+y in this head's frame)
            toward_mid = np.array([0.0, 0.0, (1.0 if p[2] < mid_z else -1.0)]) * 0.35
            d = inward + toward_mid
            d = d / np.linalg.norm(d)
            P[v] = p + d * depth * w
            moved += 1
    for v in region:
        kb.data[v].co = P[v]
    rep["keys"][kname] = {"rolled_vertices": moved, "ref_opening_mm": round(ref * 1000, 2)}
me.update()
after = WI.extract_from_bpy(*order_names)
res = WI.verify("topology_preserving", before, after, region=region, expected_blocks=len(KB))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
rep["invariants"] = WI.report_block(res)
json.dump(rep, open(spec["report"], "w"), indent=1)
print("LIP ROLL TUCK OK", json.dumps({k: v for k, v in rep.items() if k != "invariants"}))
