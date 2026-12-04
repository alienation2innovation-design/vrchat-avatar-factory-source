import bpy, sys, numpy as np
out = sys.argv[sys.argv.index("--") + 1]
body = next(o for o in bpy.data.objects if o.type == "MESH" and len(o.vertex_groups) > 30)
arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
me = body.data; names = {g.index: g.name for g in body.vertex_groups}
res = {}
tags = ("Hand", "Thumb", "Index", "Middle", "Ring", "Little")
for side in ("Left", "Right"):
    gids = {i for i, n in names.items() if n.startswith(side) and any(t in n for t in tags) and "Lower" not in n}
    idx = [v.index for v in me.vertices if v.groups and max(v.groups, key=lambda g: g.weight).group in gids]
    origin = np.array(arm.data.bones[f"{side}Hand"].head_local)
    P = np.array([me.vertices[i].co for i in idx]) - origin
    W = np.zeros((len(idx), len(gids))); order = sorted(gids)
    for r, i in enumerate(idx):
        for g in me.vertices[i].groups:
            if g.group in gids: W[r, order.index(g.group)] = g.weight
    res[side + "_P"] = P; res[side + "_W"] = W; res[side + "_idx"] = np.array(idx)
    res[side + "_groups"] = np.array([names[g] for g in order])
    ids = set(idx); res[side + "_nf"] = np.array(sum(1 for p in me.polygons if all(v in ids for v in p.vertices)))
np.savez(out, **res); print("DUMPED")
