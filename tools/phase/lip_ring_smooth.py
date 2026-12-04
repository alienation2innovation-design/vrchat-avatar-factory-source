"""Blender writer: smooth the per-key displacement of a lip ring (and its first band of neighbours) ALONG the ring, so an open-mouth key no longer zig-zags vertex to vertex against the teeth, and save a NEW .blend.  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/lip_ring_smooth.py -- spec.json
spec = {blend, out_blend, report, object, hub (vertex index of the cavity's hub or bag apex: its neighbour ring, or the ring given), ring (optional explicit vertex list), side ("lower" | "upper" | "both": which half of the ring,
        by position relative to the ring's centroid along `up`), up [0,0,1], back [0,1,0], keys (list of key names; default: every key whose zig-zag count exceeds `max_flips`), iterations (6), max_flips (2: allowed sign changes of the
        along-ring second difference), max_move_mm (2.5: no vertex moves further than this from its original key position), neighbour_band (1: how many rings of lip neighbours are smoothed with the ring, with half weight per ring),
        derivation}

WHY.  A viseme key that moves adjacent lip-edge vertices alternately up and down (here +-1.9 mm, 160-degree turns in the open vowels) makes the lower crowns cut a saw-tooth through the lip edge.  The repair smooths the KEY DELTA (not the
Basis) along the ring with a 3-tap Laplacian, keeping the ring's mean delta: the lip opens as far as before, the edge is a smooth curve.  Profile topology_preserving: only the named region moves, only in the named keys; the Basis is
bit-identical; the report measures the zig-zag (sign flips of the along-ring second difference of the key delta) and the spike before and after, and refuses unless both fell to the declared limits and no vertex moved further than
`max_move_mm`."""
import json
import os
import sys

import bpy
import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, _REPO)
from tools.phase import cavity_bag_geom as G, writer_invariants as WI  # noqa: E402

spec = json.load(open(sys.argv[sys.argv.index("--") + 1]))
if os.path.exists(spec["out_blend"]):
    raise SystemExit("REFUSED: output exists")
bpy.ops.wm.open_mainfile(filepath=spec["blend"])
ob = bpy.data.objects[spec.get("object", "Lord_Z_Base_Body")]
me = ob.data
KB = me.shape_keys.key_blocks
up = np.array(spec.get("up", [0, 0, 1]), float)
back = np.array(spec.get("back", [0, 1, 0]), float)
iterations = int(spec.get("iterations", 6))
max_flips = int(spec.get("max_flips", 2))
max_move = float(spec.get("max_move_mm", 2.5)) / 1000.0
band = int(spec.get("neighbour_band", 1))
if spec.get("ring"):
    ring = [int(v) for v in spec["ring"]]
else:
    hub = int(spec["hub"])
    fan = [p for p in me.polygons if hub in p.vertices]
    ring = sorted({v for p in fan for v in p.vertices if v != hub})
if len(ring) < 8:
    raise SystemExit("REFUSED: the ring has %d vertices" % len(ring))
order_names = [ob.name] + [o.name for o in bpy.data.objects if o.type == "MESH" and o.name != ob.name]
before = WI.extract_from_bpy(*order_names)
keys = {k.name: np.array([q.co[:] for q in k.data], np.float64) for k in KB}
basis_name = KB[0].name
B = keys[basis_name]
order, theta = G.order_ring(B[ring], back)
ring_sorted = [ring[i] for i in order]
C = B[ring].mean(axis=0)
side = spec.get("side", "lower")
sel = [v for v in ring_sorted if (side == "both") or ((B[v] - C) @ up < 0) == (side == "lower")]
# the selected arc in ring order (contiguous): keep the ring order, mark which are selected
sel_set = set(sel)
# neighbours: lip vertices adjacent to the selected arc, by edge, up to `band` rings, excluding the ring itself and any vertex of the hub's fan/bag (deeper than the ring along `back`)
adj = {}
for e in me.edges:
    a, b = e.vertices
    adj.setdefault(a, set()).add(b)
    adj.setdefault(b, set()).add(a)
ring_set = set(ring)
bands, frontier, seen = [], set(sel), set(ring)
for _ in range(band):
    nxt = set()
    for v in frontier:
        for w in adj.get(v, ()):
            if w not in seen and ((B[w] - C) @ back) <= ((B[v] - C) @ back) + 0.0005:          # stay on the lip (outside / level with the ring), never into the cavity
                nxt.add(w)
    nxt -= seen
    bands.append(sorted(nxt))
    seen |= nxt
    frontier = nxt
region = list(sel) + [v for bd in bands for v in bd]


def zigzag(delta_along):
    """(sign flips of the second difference, max |spike|) of a 1-D signal along the arc: the saw-tooth measure."""
    d2 = delta_along[:-2] - 2 * delta_along[1:-1] + delta_along[2:]
    s = np.sign(np.where(np.abs(d2) < 1e-7, 0.0, d2))
    s = s[s != 0]
    flips = int(np.sum(s[1:] != s[:-1]))
    return flips, float(np.abs(d2).max() / 2 if len(d2) else 0.0)


arc = [v for v in ring_sorted if v in sel_set]
rows, new = [], {}
targets = spec.get("keys") or [k.name for k in KB if k.name != basis_name]
for kname in targets:
    P = keys[kname].copy()
    delta = P - B
    along = delta[arc] @ up
    f0, s0 = zigzag(along)
    if not spec.get("keys") and f0 <= max_flips:
        rows.append({"key": kname, "flips_before": f0, "spike_before_mm": round(s0 * 1000, 2), "smoothed": False})
        continue
    # 3-tap Laplacian smoothing of the FULL delta vector along the arc (open arc: ends fixed), mean preserved; neighbour bands follow with half weight per ring
    D = delta[arc].copy()
    mean0 = D.mean(axis=0)
    for _ in range(iterations):
        Dn = D.copy()
        Dn[1:-1] = 0.25 * D[:-2] + 0.5 * D[1:-1] + 0.25 * D[2:]
        D = Dn
    D += (mean0 - D.mean(axis=0))
    moved = {v: D[i] - delta[v] for i, v in enumerate(arc)}
    for depth_i, bd in enumerate(bands):
        w = 0.5 ** (depth_i + 1)
        for v in bd:
            nb = [u for u in adj.get(v, ()) if u in moved]
            if nb:
                moved[v] = w * np.mean([moved[u] for u in nb], axis=0)
    static = {v for v in moved if np.linalg.norm(delta[v]) < 1e-7}                       # a vertex this key never moves stays static (the profile keeps every key's moved set), the smoothing is carried by its moved neighbours
    for v, m in moved.items():
        if v not in static:
            P[v] = P[v] + m
    f1, s1 = zigzag((P - B)[arc] @ up)
    mv = max(float(np.linalg.norm(m)) for m in moved.values())
    rows.append({"key": kname, "flips_before": f0, "spike_before_mm": round(s0 * 1000, 2), "flips_after": f1, "spike_after_mm": round(s1 * 1000, 2), "max_move_mm": round(mv * 1000, 2), "smoothed": True,
                 "mean_delta_kept_mm": round(float(np.linalg.norm((P - B)[arc].mean(axis=0) - mean0)) * 1000, 3)})
    new[kname] = P
bad = [r for r in rows if r.get("smoothed") and (r["flips_after"] > max_flips or r["max_move_mm"] > max_move * 1000 + 1e-6 or r["spike_after_mm"] > r["spike_before_mm"] + 1e-6)]
if not new:
    json.dump({"refused": ["no key exceeded max_flips=%d" % max_flips], "rows": rows}, open(spec["report"], "w"), indent=1)
    raise SystemExit("REFUSED: nothing to smooth")
if bad:
    json.dump({"refused": bad, "rows": rows}, open(spec["report"], "w"), indent=1)
    raise SystemExit("REFUSED: %s" % [(r["key"], r["flips_after"], r["max_move_mm"]) for r in bad][:6])
for k in KB:
    if k.name in new:
        k.data.foreach_set("co", new[k.name].astype(np.float32).ravel())
me.update()
after = WI.extract_from_bpy(*order_names)
res = WI.verify("topology_preserving", before, after, region=region, expected_blocks=len(KB))
WI.require(res)
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
rep = {"ring": len(ring), "arc": len(arc), "side": side, "neighbour_bands": [len(b) for b in bands], "keys_smoothed": sorted(new), "rows": rows, "invariants": WI.report_block(res)}
json.dump(rep, open(spec["report"], "w"), indent=1)
print("LIP RING SMOOTH OK", json.dumps({k: v for k, v in rep.items() if k not in ("rows", "invariants")}))
