"""Blender writer (identity only): bind a repaired texture to a candidate so that a TEXTURE-ONLY repair has its own candidate bytes.  Avatar-agnostic.

    blender -b --factory-startup --python-exit-code 1 --python tools/phase/texture_bind.py -- spec.json
spec = {blend, out_blend, report, image (the datablock name of the texture being replaced, e.g. "albedo-SW2.png"), new_png (the repaired file), derivation}

WHY.  A texture-only writer (albedo_despeckle, normal_flatten_region) produces a PNG and leaves the .blend untouched, so the successor would carry the PARENT's bytes and the candidate identity (the blend's sha256) could not tell them apart.
This writer repoints the named image datablock at the repaired PNG (same size, same colour space) and saves a NEW .blend.  Nothing else changes: the saved file is reopened and checked with the texture_only invariants (every mesh, UV, weight, key, material and
every texel outside the changed set bit-identical to the parent; the changed texels are exactly the new PNG's differences from the old image)."""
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
img = bpy.data.images.get(spec["image"])
if img is None:
    raise SystemExit("REFUSED: no image datablock named %r" % spec["image"])
W, H = img.size
old = np.array(img.pixels[:], dtype=np.float32).reshape(H, W, 4)
new_img = bpy.data.images.load(spec["new_png"], check_existing=False)
if tuple(new_img.size) != (W, H):
    raise SystemExit("REFUSED: the repaired texture is %s, the datablock is %s" % (tuple(new_img.size), (W, H)))
new = np.array(new_img.pixels[:], dtype=np.float32).reshape(H, W, 4)
q = lambda a: np.rint(a[:, :, :3] * 255.0).astype(np.int32)
diff = (q(new) != q(old)).any(axis=2)
names = [o.name for o in bpy.data.objects if o.type == "MESH"]
before = dict(WI.extract_from_bpy(*names), image=q(old))
colourspace = img.colorspace_settings.name
img.filepath = spec["new_png"]
img.reload()
img.colorspace_settings.name = colourspace
bpy.ops.wm.save_as_mainfile(filepath=spec["out_blend"], compress=False)
bpy.ops.wm.open_mainfile(filepath=spec["out_blend"])
img2 = bpy.data.images[spec["image"]]
after = dict(WI.extract_from_bpy(*[o.name for o in bpy.data.objects if o.type == "MESH"]), image=q(np.array(img2.pixels[:], dtype=np.float32).reshape(H, W, 4)))
res = WI.verify("texture_only", before, after, texel_mask=diff)
WI.require(res)
rep = {"image": spec["image"], "new_png": spec["new_png"], "changed_texels": int(diff.sum()), "size": [W, H], "invariants": WI.report_block(res)}
json.dump(rep, open(spec["report"], "w"), indent=1, default=str)
print("TEXTURE BOUND", json.dumps({k: v for k, v in rep.items() if k != "invariants"}))
