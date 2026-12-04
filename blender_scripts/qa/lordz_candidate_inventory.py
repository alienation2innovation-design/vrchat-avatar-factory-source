"""READ-ONLY inventory of a candidate blend's visible objects (run BEFORE a garment preview is published).

    blender -b <candidate.blend> --python blender_scripts/qa/lordz_candidate_inventory.py -- <out.json>

Per mesh object: name, face count, hidden flags, material names, and EVERY image its materials read (path and sha256 of the bytes): the approved body's slots are listed like any other object, so rejected clothing painted into the body atlas shows up by hash.  Nothing is saved but the json."""
import hashlib
import json
import sys

import bpy

OUT = sys.argv[sys.argv.index("--") + 1]


def sha(im):
    try:
        if im.packed_file:
            return hashlib.sha256(bytes(im.packed_file.data)).hexdigest()
        return hashlib.sha256(open(bpy.path.abspath(im.filepath), "rb").read()).hexdigest()
    except Exception:
        return None


inv = []
for o in bpy.data.objects:
    if o.type != "MESH":
        continue
    imgs, seen = [], set()
    for m in o.data.materials:
        if m and m.use_nodes:
            for nd in m.node_tree.nodes:
                if nd.type == "TEX_IMAGE" and nd.image and nd.image.name not in seen:
                    seen.add(nd.image.name)
                    imgs.append({"path": bpy.path.abspath(nd.image.filepath), "sha256": sha(nd.image)})
    inv.append({"object": o.name, "faces": len(o.data.polygons), "hidden_viewport": bool(o.hide_viewport or o.hide_get()), "hidden_render": bool(o.hide_render), "materials": [m.name for m in o.data.materials if m], "images": imgs})
json.dump(inv, open(OUT, "w"), indent=1)
print("inventory written", OUT, len(inv))
