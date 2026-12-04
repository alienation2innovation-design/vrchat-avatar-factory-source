"""Read-only: per-vertex hashes of the approved body, so a DECLARED body attachment region can be verified exactly (which vertices changed, and nothing else).

    blender -b <file.blend> --python blender_scripts/qa/lordz_body_vertex_hashes.py -- <out.json>

pos[i]   hash of vertex i's basis coordinates (rounded to 1e-7 m)
keys[i]  hash of vertex i's shape-key DELTAS (key coordinate minus basis coordinate, every key block): a region edit that moves every key together keeps them
limb     indices of the vertices weighted >= 0.5 to arm / hand / finger bones, and one hash over their positions (the limbs never belong to a garment region)
Nothing is saved."""
import hashlib
import json
import struct
import sys

import bpy
import numpy as np

OUT = sys.argv[sys.argv.index("--") + 1]
LIMB_KEYS = ("Arm", "Hand", "Thumb", "Index", "Middle", "Ring", "Little")
body = bpy.data.objects["Beeruz_Body"]
me = body.data
n = len(me.vertices)
P = np.empty(n * 3)
me.vertices.foreach_get("co", P)
P = np.round(P.reshape(-1, 3), 7)


def h(b):
    return hashlib.sha256(b).hexdigest()[:12]


pos = [h(struct.pack("<3d", *P[i])) for i in range(n)]
keys = []
if me.shape_keys:
    deltas = []
    for kb in me.shape_keys.key_blocks:
        K = np.empty(n * 3)
        kb.data.foreach_get("co", K)
        deltas.append(np.round(K.reshape(-1, 3) - P, 5) + 0.0)       # + 0.0 folds -0.0 into 0.0 (a zero delta must hash the same wherever it came from)
    for i in range(n):
        keys.append(h(b"".join(struct.pack("<3d", *d[i]) for d in deltas)))
else:
    keys = ["-"] * n
limb_idx = {g.index for g in body.vertex_groups if any(k in g.name for k in LIMB_KEYS)}
limb = [i for i, v in enumerate(me.vertices) if sum(gg.weight for gg in v.groups if gg.group in limb_idx) >= 0.5]
res = {"schema": "af-body-vertex-hashes/1", "blend_file_sha256": hashlib.sha256(open(bpy.data.filepath, "rb").read()).hexdigest(), "vertex_count": n, "pos": pos, "keys": keys,
       "limb_indices": limb, "limb_pos_sha256": hashlib.sha256(P[limb].tobytes()).hexdigest()}
json.dump(res, open(OUT, "w"))
print("body vertex hashes written", OUT, n, len(limb))
