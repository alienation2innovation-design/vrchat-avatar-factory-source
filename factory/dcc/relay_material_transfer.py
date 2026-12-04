"""Finite Relay source-material delivery. No Blender imports or Unity acceptance.

The Blender exporter may import material_intent without Pillow. Host prepare
alone lazily decodes images and reuses the existing metallic/smoothness packer.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import json
import math
from pathlib import Path
import re


class Refused(RuntimeError):
    pass


def need(ok, message):
    if not ok:
        raise Refused(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def _number(value, lo=0., hi=1.):
    need(type(value) in (float, int) and math.isfinite(value) and lo <= value <= hi, "unsupported numeric material value")
    return float(value)


def _constant(route, size=None):
    need(isinstance(route, dict) and set(route) == {"value"}, "constant source socket required")
    v = route["value"]
    if size is None:
        return _number(v)
    need(isinstance(v, list) and len(v) == size, "invalid constant vector")
    return [_number(x) for x in v]


def _image(route, colorspace):
    need(isinstance(route, dict) and set(route) == {"image", "channel", "uv", "colorspace"}, "unsupported image route")
    need(isinstance(route["image"], str) and re.fullmatch("[0-9a-f]{64}", route["image"])
         and route["channel"] == "Color" and route["colorspace"] == colorspace
         and isinstance(route["uv"], str) and route["uv"] and route["uv"] != "ACTIVE", "invalid image role/color space/UV")
    return {"image": route["image"], "uv": route["uv"], "colorspace": colorspace,
            "sampler": {"filter": "Linear", "wrap": "REPEAT"}}


# Other Blender 4.5 Principled sockets may be recorded only at their inactive
# defaults. New sockets/features need explicit handling, never silent omission.
_INACTIVE = {"IOR": 1.5, "Diffuse Roughness": 0., "Subsurface Weight": 0.,
    "Subsurface Radius": [1., .2, .1], "Subsurface Scale": .05, "Subsurface IOR": 1.4,
    "Subsurface Anisotropy": 0., "Specular IOR Level": .5, "Specular Tint": [1.,1.,1.,1.],
    "Anisotropic": 0., "Anisotropic Rotation": 0., "Tangent": [0.,0.,0.],
    "Transmission Weight": 0., "Coat Weight": 0., "Coat Roughness": .03, "Coat IOR": 1.5,
    "Coat Tint": [1.,1.,1.,1.], "Coat Normal": [0.,0.,0.], "Sheen Weight": 0.,
    "Sheen Roughness": .5, "Sheen Tint": [1.,1.,1.,1.], "Thin Film Thickness": 0., "Thin Film IOR": 1.33}


def _default_equal(value, expected):
    if isinstance(expected, list):
        return isinstance(value, list) and len(value) == len(expected) and all(_default_equal(x,y) for x,y in zip(value,expected))
    return type(value) in (float,int) and math.isfinite(value) and abs(value-expected) <= 1e-6


def material_intent(material):
    """Interpret only direct color, B/G packed MR, constant and tangent-normal routes."""
    need(isinstance(material,dict) and set(material) == {"principled","backface_culling"}
         and type(material["backface_culling"]) is bool, "invalid source material")
    s = material["principled"]
    required = {"Base Color","Metallic","Roughness","Normal","Alpha","Emission Color","Emission Strength"}
    need(isinstance(s,dict) and required <= set(s) and set(s) <= required | set(_INACTIVE) | {"Weight"}, "unimplemented Principled feature")
    need(all(isinstance(v,dict) for v in s.values()), "material socket route object required")
    for k in set(s) - required:
        need(isinstance(s[k],dict) and set(s[k]) == {"value"}, "linked inactive material feature")
        if k == "Weight":
            need(type(s[k]["value"]) in (float,int) and s[k]["value"] in (0.,1.), "unsupported hidden Weight")
        else:
            need(_default_equal(s[k]["value"], _INACTIVE[k]), "unimplemented Principled feature: " + k)
    need(_constant(s["Alpha"]) == 1. and _constant(s["Emission Strength"]) == 0., "only opaque nonemissive source supported")
    _constant(s["Emission Color"],4)
    if "value" in s["Base Color"]:
        base = {"factor": _constant(s["Base Color"],4)}
        need(base["factor"][3] == 1., "transparent base color unsupported")
    else:
        base = {**_image(s["Base Color"],"sRGB"), "factor": [1.,1.,1.,1.]}
    if "value" in s["Metallic"] and "value" in s["Roughness"]:
        mr = {"metallic": _constant(s["Metallic"]), "smoothness": 1. - _constant(s["Roughness"])}
    else:
        m, r = s["Metallic"], s["Roughness"]
        need(isinstance(m,dict) and isinstance(r,dict) and set(m) == set(r) == {"component","input"}
             and m["component"] == "Blue" and r["component"] == "Green" and m["input"] == r["input"], "only matched glTF B/G packed metallic/roughness supported")
        mr = {**_image(m["input"],"Non-Color"), "metallic_channel":"B", "roughness_channel":"G"}
    if "value" in s["Normal"]:
        need(_constant(s["Normal"],3) == [0.,0.,0.], "nonzero constant normal unsupported")
        normal = {"status":"ABSENT_IN_SOURCE"}
    else:
        n = s["Normal"]
        need(isinstance(n,dict) and set(n) == {"normal","strength","uv"}, "unsupported normal route")
        normal = {**_image(n["normal"],"Non-Color"), "strength":_constant(n["strength"]), "binding_status":"UNITY_BINDING_REQUIRED"}
        need(n["uv"] == normal["uv"], "normal tangent UV differs from image UV")
    uv = {a["uv"] for a in (base,mr,normal) if "uv" in a}
    need(len(uv) <= 1, "multiple material UV domains unsupported")
    return {"base_color":base,"metallic_roughness":mr,"normal":normal,
            "cull":"Back" if material["backface_culling"] else "Off",
            "alpha_mode":"OPAQUE","emission_strength":0.,"shader_translation":"STANDARD_PROPERTIES_NOT_RENDER_PARITY"}


def validate_bindings(materials, slots, uv_layers):
    need(isinstance(materials,dict) and materials and isinstance(slots,dict) and slots and set(slots) == set(uv_layers), "invalid material/mesh inventory")
    need(all(isinstance(k,str) and k for k in materials), "invalid material name")
    intents = {k:material_intent(v) for k,v in materials.items()}
    used = set()
    for mesh, names in slots.items():
        need(isinstance(mesh,str) and mesh and isinstance(names,list) and names and all(n in materials for n in names), "unknown mesh material binding")
        layers = uv_layers[mesh]
        need(isinstance(layers,list) and all(isinstance(x,str) and x for x in layers) and len(layers)==len(set(layers)), "invalid UV inventory")
        for name in names:
            used.add(name)
            for role in ("base_color","metallic_roughness","normal"):
                row = intents[name][role]
                need("uv" not in row or (layers and row["uv"] == layers[0]), "Unity Standard delivery requires first UV layer")
    need(used == set(materials), "unbound source material")
    return intents


def _read(path):
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
        need(isinstance(value,dict), "bound JSON object required")
        return value
    except (OSError,ValueError) as exc:
        raise Refused("invalid/missing bound JSON") from exc


def _pin(base, record):
    need(isinstance(record,dict) and isinstance(record.get("path"),str)
         and record["path"] and isinstance(record.get("sha256"),str)
         and re.fullmatch("[0-9a-f]{64}",record["sha256"]), "invalid file binding")
    p = Path(record["path"]); p = (p if p.is_absolute() else Path(base)/p).resolve()
    need(p.is_file() and sha(p.read_bytes()) == record["sha256"], "missing/changed bound input: " + p.name)
    if "bytes" in record:
        need(type(record["bytes"]) is int and p.stat().st_size == record["bytes"], "file byte count differs")
    return p


def _decode(data):
    from PIL import Image
    import numpy as np
    try:
        image = Image.open(io.BytesIO(data)); fmt = image.format
        need(fmt in ("PNG","JPEG") and image.mode in ("RGB","RGBA"), "only RGB/RGBA 8-bit PNG/JPEG supported")
        if fmt == "PNG":
            need(data[24] == 8, "only 8-bit PNG supported")
        image.load(); pixels = np.asarray(image)
        need(pixels.dtype == np.uint8, "only 8-bit image data supported")
        return pixels, ".png" if fmt == "PNG" else ".jpg"
    except (OSError,ValueError) as exc:
        raise Refused("invalid texture image") from exc


def _build(export_receipt):
    # Host-only imports. Blender uses the pure graph functions above.
    from PIL import Image
    from tools.af.skin_lift_bake import pack_metal_smoothness
    receipt_path = Path(export_receipt).resolve(); receipt = _read(receipt_path)
    need(receipt.get("schema") == "af-relay-export-receipt/1" and receipt.get("status") == "FBX_GEOMETRY_VERIFIED_MATERIAL_DELIVERY_PENDING"
         and receipt.get("acceptance_gate") is False, "sidecar export receipt required")
    report_path = _pin(receipt_path.parent,receipt.get("export_report")); report = _read(report_path)
    side_path = _pin(receipt_path.parent,receipt.get("material_sidecar")); side = _read(side_path)
    fbx = _pin(receipt_path.parent,receipt.get("candidate"))
    need(report.get("schema") == "af-relay-export-report/2" and report.get("geometry_round_trip_clean") is True
         and report.get("status") == receipt["status"] and report.get("acceptance_gate") is False
         and _pin(report_path.parent,report.get("material_sidecar")) == side_path
         and _pin(report_path.parent,report.get("export")) == fbx, "export report binding differs")
    fields = {"schema","source_blend","fbx","source_materials","mesh_material_slots","mesh_uv_layers","source_textures","fbx_observed_materials","fbx_observed_image_sha256","unity_readback","acceptance_gate"}
    need(isinstance(side,dict) and set(side) == fields and side["schema"] == "af-relay-material-source/1"
         and side["acceptance_gate"] is False and side["unity_readback"] == "REQUIRED_NOT_RUN", "invalid source sidecar")
    blend = _pin(side_path.parent,side["source_blend"])
    need(_pin(side_path.parent,side["fbx"]) == fbx
         and _pin(report_path.parent,{"path":report.get("source_blend"),"sha256":report.get("source_sha256")}) == blend, "source/FBX sidecar binding differs")
    materials = validate_bindings(side["source_materials"],side["mesh_material_slots"],side["mesh_uv_layers"])
    need(isinstance(side["fbx_observed_materials"],dict) and set(side["fbx_observed_materials"]) == set(materials), "observed FBX material inventory differs")
    pins = {receipt_path,report_path,side_path,fbx,blend,Path(__file__).resolve(),Path(__file__).resolve().parents[2]/"tools/af/skin_lift_bake.py"}
    images = {}; payloads = {}; originals = []
    need(isinstance(side["source_textures"],list), "texture inventory required")
    for row in side["source_textures"]:
        path = _pin(side_path.parent,row); pins.add(path); data = path.read_bytes(); pixels,suffix = _decode(data)
        digest = row["sha256"]; need(sha(data) == digest, "texture changed while reading")
        filename = digest + suffix
        images[digest] = (pixels, filename)
        payloads[filename] = data
        originals.append({"source":str(path),"sha256":digest,"file":filename,"bytes":len(data)})
    overrides = []; conversions = []
    for index,(name,row) in enumerate(sorted(materials.items())):
        override = {"name":"RelaySourceMaterial_" + str(index),"source_material":name,"exclude_renderers":[]}
        for role in ("base_color","metallic_roughness","normal"):
            part = row[role]
            if "image" in part:
                need(part["image"] in images, "missing source image bytes")
                pixels, filename = images[part["image"]]; part["file"] = filename
                if role == "base_color":
                    override["main_texture"] = filename
                    # Alpha is disconnected in the source; Standard multiplies it.
                    need(pixels.shape[2] == 3 or (pixels[...,3] == 255).all(), "nonopaque source image alpha requires explicit conversion")
                elif role == "metallic_roughness":
                    need(filename.endswith(".png"), "lossy packed data map unsupported")
                    packed = pack_metal_smoothness(pixels[...,2],pixels[...,1])
                    buf = io.BytesIO(); Image.fromarray(packed).save(buf,format="PNG"); data = buf.getvalue()
                    target = sha(data) + "_metalgloss.png"; payloads[target] = data
                    part["packed_file"] = target
                    override["metallic_smoothness_map"] = target
                    conversions.append({"source_sha256":part["image"],"file":target,"sha256":sha(data),
                      "layout":"RGB=source.B; A=255-source.G", "data_colorspace":"LINEAR_NO_SRGB", "pixel_sha256":sha(packed.tobytes()),
                      "shape":list(packed.shape), "max_integer_error":0})
        if "main_texture" in override or "metallic_smoothness_map" in override:
            overrides.append(override)
    pinrows = [{"path":str(p),"sha256":sha(p.read_bytes()),"bytes":p.stat().st_size} for p in sorted(pins)]
    result = {"schema":"af-relay-material-delivery/1","status":"SOURCE_MATERIALS_DELIVERED_UNITY_READBACK_REQUIRED","acceptance_gate":False,
      "export_receipt":{"path":str(receipt_path),"sha256":sha(receipt_path.read_bytes())},"inputs":pinrows,
      "source_materials":side["source_materials"],"materials":materials,"mesh_material_slots":side["mesh_material_slots"],
      "fbx_observed_materials":side["fbx_observed_materials"],"fbx_observed_image_sha256":side["fbx_observed_image_sha256"],
      "source_textures":originals,"conversions":conversions,
      "outputs":[{"path":k,"sha256":sha(v),"bytes":len(v)} for k,v in sorted(payloads.items())],
      "unity_manifest_proposal":{"source_assets":{"textures":sorted(payloads)},"material_overrides":overrides,
        "instruction":"Proposal only. Rebase texture paths into source_assets; bind source-side expected scalars, culling, UV/sampler and normals separately. Current override API cannot set all of them."},
      "unverified":["Unity saved original-renderer read-back","shader render parity","culling","effective tint/scalars","normal binding and tangent parity","UV/sampler/importer/compression/mips","runtime appearance"]}
    return result,payloads


def prepare(export_receipt, out):
    out = Path(out).resolve()
    need(not out.exists() and not out.is_symlink(), "fresh material delivery directory required")
    result,payloads = _build(export_receipt)
    need(all(out != Path(r["path"]) and out not in Path(r["path"]).parents for r in result["inputs"]), "output overlaps source")
    out.mkdir(parents=True,exist_ok=False)
    for name,data in payloads.items():
        with (out/name).open("xb") as f:f.write(data)
    # Recheck every source and code pin before success evidence.
    for row in result["inputs"]:_pin(out,row)
    with (out/"receipt.json").open("x",encoding="utf-8") as f:json.dump(result,f,indent=2,allow_nan=False);f.write("\n")
    verify_delivery(out/"receipt.json")
    return result


def verify_delivery(path):
    """Recompute expected packing/bindings from the pinned export, not receipt claims."""
    path = Path(path).resolve(); observed = _read(path)
    source = _pin(path.parent,observed.get("export_receipt"))
    for row in observed.get("inputs",[]):_pin(path.parent,row)
    expected,payloads = _build(source)
    need(observed == expected, "material delivery receipt differs from recomputed source")
    for name,data in payloads.items():
        p = path.parent/name
        need(p.is_file() and p.read_bytes() == data, "material delivery output changed")
    return observed


def main(argv=None):
    p = argparse.ArgumentParser(); p.add_argument("--export-receipt",required=True);p.add_argument("--out",required=True)
    a = p.parse_args(argv)
    try:
        report = prepare(a.export_receipt,a.out)
    except (Refused,OSError,ValueError) as exc:
        print(json.dumps({"status":"REFUSED","reason":str(exc)}));return 1
    print(json.dumps({"status":report["status"],"receipt":str(Path(a.out).resolve()/"receipt.json"),"acceptance_gate":False}));return 0


if __name__ == "__main__":
    raise SystemExit(main())
