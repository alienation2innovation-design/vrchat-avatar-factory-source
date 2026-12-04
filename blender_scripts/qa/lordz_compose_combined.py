"""Compose the COMBINED Lord Z candidate: approved assembled geometry b328e382 + the replayed candidate04 appearance maps.  MATERIAL images only; no vertex, face, UV, weight, shape key, modifier or object is touched
(the geometry digest tool proves it afterwards).  The source blend is opened and the result saved to a NEW path (copy=True); the source file is never written.

    blender -b <b328e382 rigged.blend> --python blender_scripts/qa/lordz_compose_combined.py -- <maps_dir> <out.blend>

Materials touched: `LB_Beeruz_Body` (body slot 0; the eyes use it too, but their UV texels are excluded from the changed domain) and `AF_LimbGarment` (both separate cuff objects).  `Material_0` / `Material_0.001` (hands and arms) are NOT touched."""
import sys
from pathlib import Path

import bpy
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

MAPS = Path(sys.argv[sys.argv.index("--") + 1])
OUT = sys.argv[sys.argv.index("--") + 2]
TOUCHED = {"LB_Beeruz_Body": {"basecolor": "body_base.png", "metallic": "body_metal.png", "roughness": "body_roughness.png", "normal": "body_normal.png", "emission": "body_emission.png"},
           "AF_LimbGarment": {"base": "cuff_base.png", "mr": "cuff_mr.png", "normal": "cuff_normal.png", "emission": "cuff_emission.png"}}
report = {}


def load(name, colorspace):
    im = bpy.data.images.load(str(MAPS / name), check_existing=False)
    im.colorspace_settings.name = colorspace
    return im


for mname, spec in TOUCHED.items():
    mat = bpy.data.materials[mname]
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    swapped = []
    for n in nt.nodes:
        if n.type != "TEX_IMAGE" or n.image is None:
            continue
        nm = n.image.name.lower()
        for key, fname in spec.items():
            if key == "emission" or key not in nm:
                continue
            cs = "sRGB" if key in ("basecolor", "base") else "Non-Color"
            old = n.image.name
            n.image = load(fname, cs)
            swapped.append([old, fname])
            break
    em = load(spec["emission"], "sRGB")
    en = nt.nodes.new("ShaderNodeTexImage")
    en.image = em
    for l in list(bsdf.inputs["Emission Color"].links):
        nt.links.remove(l)
    nt.links.new(en.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = 1.0
    report[mname] = {"swapped": swapped, "emission_added": spec["emission"]}
    assert len(swapped) == len(spec) - 1, (mname, swapped)
bpy.ops.wm.save_as_mainfile(filepath=OUT, copy=True, relative_remap=False)
_sr_stage_report.write_stage_report(_SRPath(OUT), stage='lordz_compose_combined')
import json
print("COMPOSED", OUT)
print(json.dumps(report))
