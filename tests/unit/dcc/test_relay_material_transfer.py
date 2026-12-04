"""Bound source material delivery; host conversion is not Unity acceptance."""
import copy
import hashlib
import importlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest


def module():
    return importlib.import_module("factory.dcc.relay_material_transfer")


def image_bytes(pixels):
    b=io.BytesIO(); Image.fromarray(np.asarray(pixels, dtype=np.uint8)).save(b,format="PNG"); return b.getvalue()


def h(b):return hashlib.sha256(b).hexdigest()


def material(main="a"*64, mr="b"*64):
    image=lambda digest,space:{"image":digest,"channel":"Color","uv":"UVMap","colorspace":space}
    src=image(mr,"Non-Color")
    return {"principled":{"Base Color":image(main,"sRGB"),
      "Metallic":{"component":"Blue","input":src},"Roughness":{"component":"Green","input":copy.deepcopy(src)},
      "Normal":{"value":[0.,0.,0.]},"Alpha":{"value":1.},
      "Emission Color":{"value":[1.,1.,1.,1.]},"Emission Strength":{"value":0.}},"backface_culling":False}


def test_extracts_effective_source_channels_not_inactive_socket_defaults():
    row=module().material_intent(material())
    assert row["metallic_roughness"]["metallic_channel"] == "B"
    assert row["metallic_roughness"]["roughness_channel"] == "G"
    assert row["base_color"]["factor"] == [1.,1.,1.,1.]
    assert row["normal"] == {"status":"ABSENT_IN_SOURCE"}
    assert row["cull"] == "Off"


@pytest.mark.parametrize("change",["swap","different_map","srgb_data","uv","emission","alpha","unsupported","coat","nonfinite","normal_scale"])
def test_unimplemented_source_shader_features_refuse(change):
    m=module();a=material();s=a["principled"]
    if change=="swap":s["Metallic"]["component"]="Red"
    if change=="different_map":s["Roughness"]["input"]["image"]="c"*64
    if change=="srgb_data":s["Metallic"]["input"]["colorspace"]="sRGB"
    if change=="uv":s["Roughness"]["input"]["uv"]="Other"
    if change=="emission":s["Emission Strength"]["value"]=1.
    if change=="alpha":s["Alpha"]["value"]=.4
    if change=="unsupported":s["Magic"]={"value":0.}
    if change=="coat":s["Coat Weight"]={"value":.5}
    if change=="nonfinite":s["Alpha"]["value"]=float("nan")
    if change=="normal_scale":s["Normal"]={"normal":{"image":"c"*64,"channel":"Color","uv":"UVMap","colorspace":"Non-Color"},"strength":{"value":-1.},"uv":"UVMap"}
    with pytest.raises(m.Refused):m.material_intent(a)


def packet(tmp_path):
    main=image_bytes([[[10,20,30],[40,50,60]]]);mr=image_bytes([[[17,20,230],[199,180,40]]])
    blend=tmp_path/"rig.blend";blend.write_bytes(b"fixture source blend; not Blender evidence")
    fbx=tmp_path/"relay.fbx";fbx.write_bytes(b"fixture FBX; not Blender evidence")
    pins=lambda p:{"path":p.name,"sha256":h(p.read_bytes())}
    materials={"Skin":material(h(main),h(mr))}
    textures=[]
    for label,data in [("main",main),("mr",mr)]:
        p=tmp_path/(label+".png");p.write_bytes(data);textures.append({**pins(p),"bytes":len(data),"name":label})
    side={"schema":"af-relay-material-source/1","source_blend":pins(blend),"fbx":pins(fbx),
      "source_materials":materials,"mesh_material_slots":{"Body":["Skin"]},"mesh_uv_layers":{"Body":["UVMap"]},
      "source_textures":textures,"fbx_observed_materials":{"Skin":{"principled":{},"backface_culling":True}},
      "fbx_observed_image_sha256":[],"unity_readback":"REQUIRED_NOT_RUN","acceptance_gate":False}
    p=tmp_path/"source-materials.json";p.write_text(json.dumps(side))
    rp=tmp_path/"export-report.json";rp.write_text(json.dumps({"schema":"af-relay-export-report/2","source_blend":str(blend),"source_sha256":h(blend.read_bytes()),"export":pins(fbx),"material_sidecar":pins(p),"geometry_round_trip_clean":True,"status":"FBX_GEOMETRY_VERIFIED_MATERIAL_DELIVERY_PENDING","acceptance_gate":False}))
    receipt=tmp_path/"receipt.json";receipt.write_text(json.dumps({"schema":"af-relay-export-receipt/1","candidate":pins(fbx),"export_report":pins(rp),"material_sidecar":pins(p),"status":"FBX_GEOMETRY_VERIFIED_MATERIAL_DELIVERY_PENDING","acceptance_gate":False}))
    return receipt,side,main,mr


def test_real_png_conversion_exact_channels_and_original_bytes(tmp_path):
    m=module();receipt,side,main,mr=packet(tmp_path);out=tmp_path/"delivery"
    result=m.prepare(receipt,out)
    assert result["status"] == "SOURCE_MATERIALS_DELIVERED_UNITY_READBACK_REQUIRED"
    assert result["acceptance_gate"] is False
    override=result["unity_manifest_proposal"]["material_overrides"][0]
    assert set(override)=={"name","source_material","exclude_renderers","main_texture","metallic_smoothness_map"}
    assert (out/override["main_texture"]).read_bytes()==main
    actual=np.asarray(Image.open(out/override["metallic_smoothness_map"]))
    assert actual.tolist()==[[[230,230,230,235],[40,40,40,75]]]
    assert result["materials"]["Skin"]["normal"]["status"]=="ABSENT_IN_SOURCE"
    assert "culling" in result["unverified"]
    assert m.verify_delivery(out/"receipt.json")["status"]==result["status"]
    assert Image.open(io.BytesIO(mr)).getpixel((0,0)) == (17,20,230)


@pytest.mark.parametrize("target",["blend","fbx","main","mr","sidecar","report"])
def test_bound_input_tampering_refuses_before_output(tmp_path,target):
    m=module();receipt,_,_,_=packet(tmp_path)
    names={"blend":"rig.blend","fbx":"relay.fbx","main":"main.png","mr":"mr.png","sidecar":"source-materials.json","report":"export-report.json"}
    with (tmp_path/names[target]).open("ab") as f:f.write(b"changed")
    out=tmp_path/"delivery"
    with pytest.raises(m.Refused):m.prepare(receipt,out)
    assert not out.exists()


def test_existing_output_refused_and_packed_output_reverified(tmp_path):
    m=module();receipt,_,_,_=packet(tmp_path);out=tmp_path/"delivery";result=m.prepare(receipt,out)
    with pytest.raises(m.Refused):m.prepare(receipt,out)
    f=out/result["unity_manifest_proposal"]["material_overrides"][0]["metallic_smoothness_map"]
    f.write_bytes(b"bad")
    with pytest.raises(m.Refused):m.verify_delivery(out/"receipt.json")


def test_explicit_normal_route_is_delivered_but_not_claimed_auto_bound():
    m=module();a=material();a["principled"]["Normal"]={"normal":{"image":"c"*64,"channel":"Color","uv":"UVMap","colorspace":"Non-Color"},"strength":{"value":.8},"uv":"UVMap"}
    row=m.material_intent(a)
    assert row["normal"]["image"]=="c"*64
    assert row["normal"]["strength"]==.8
    assert row["normal"]["binding_status"]=="UNITY_BINDING_REQUIRED"


def test_constant_material_has_explicit_smoothness_without_fake_texture():
    a=material();a["principled"].update({"Base Color":{"value":[.2,.4,.6,1.]},"Metallic":{"value":.1},"Roughness":{"value":.75}})
    row=module().material_intent(a)
    assert row["metallic_roughness"]=={"metallic":.1,"smoothness":.25}
    assert row["base_color"]=={"factor":[.2,.4,.6,1.]}


def rebind_packet(tmp_path,receipt_path,side):
    side_path=tmp_path/"source-materials.json";side_path.write_text(json.dumps(side))
    report_path=tmp_path/"export-report.json";report=json.loads(report_path.read_text());report["material_sidecar"]["sha256"]=h(side_path.read_bytes());report_path.write_text(json.dumps(report))
    receipt=json.loads(receipt_path.read_text());receipt["material_sidecar"]["sha256"]=h(side_path.read_bytes());receipt["export_report"]["sha256"]=h(report_path.read_bytes());receipt_path.write_text(json.dumps(receipt))


@pytest.mark.parametrize("change",["unlisted_image","unsupported_sampler","uv_missing","unbound_material","textureless_material","nonopaque_alpha","sixteen_bit","json_array"])
def test_semantic_packet_refusals_are_not_just_digest_checks(tmp_path,change):
    m=module();receipt,side,_,_=packet(tmp_path)
    if change=="unlisted_image":side["source_textures"]=side["source_textures"][:1]
    if change=="unsupported_sampler":side["source_materials"]["Skin"]["principled"]["Base Color"]["wrap"]="CLAMP"
    if change=="uv_missing":side["mesh_uv_layers"]["Body"]=["Other"]
    if change=="unbound_material":side["mesh_material_slots"]["Body"]=["Missing"]
    if change=="textureless_material":side["source_materials"]["Skin"]["principled"]["Normal"]={"normal":{"image":"c"*64,"channel":"Color","uv":"UVMap","colorspace":"Non-Color"},"strength":{"value":1.},"uv":"UVMap"}
    if change in ("nonopaque_alpha","sixteen_bit"):
        b=io.BytesIO()
        if change=="nonopaque_alpha":Image.fromarray(np.array([[[10,20,30,128]]],np.uint8)).save(b,format="PNG")
        else:Image.fromarray(np.array([[40000]],np.uint16)).save(b,format="PNG")
        data=b.getvalue();(tmp_path/"main.png").write_bytes(data);side["source_textures"][0].update(sha256=h(data),bytes=len(data));side["source_materials"]["Skin"]["principled"]["Base Color"]["image"]=h(data)
    rebind_packet(tmp_path,receipt,side)
    if change=="json_array":receipt.write_text("[]")
    with pytest.raises(m.Refused):m.prepare(receipt,tmp_path/"delivery")
    assert not (tmp_path/"delivery").exists()


def test_forged_success_with_rehashed_bad_conversion_still_refuses(tmp_path):
    m=module();receipt,_,_,_=packet(tmp_path);out=tmp_path/"delivery";result=m.prepare(receipt,out)
    packed=result["conversions"][0]["file"];bad=image_bytes([[[0,0,0,0],[0,0,0,0]]]);(out/packed).write_bytes(bad)
    for row in result["outputs"]:
        if row["path"]==packed:row.update(sha256=h(bad),bytes=len(bad))
    result["conversions"][0]["sha256"]=h(bad)
    (out/"receipt.json").write_text(json.dumps(result))
    with pytest.raises(m.Refused,match="recomputed"):m.verify_delivery(out/"receipt.json")


def test_exporter_graph_helper_import_needs_no_pillow(monkeypatch):
    import builtins
    import importlib.util
    real_import=builtins.__import__
    def guarded(name,*args,**kwargs):
        if name=="PIL" or name.startswith("PIL."):raise AssertionError("Blender has no Pillow")
        return real_import(name,*args,**kwargs)
    spec=importlib.util.spec_from_file_location("relay_material_blender_import",Path(module().__file__))
    instance=importlib.util.module_from_spec(spec)
    monkeypatch.setattr(builtins,"__import__",guarded)
    spec.loader.exec_module(instance)
    assert instance.material_intent(material())["normal"]["status"]=="ABSENT_IN_SOURCE"


@pytest.mark.parametrize("value",[None,[],0,"unimplemented"])
def test_malformed_source_socket_is_a_clean_refusal(value):
    m=module();a=material();a["principled"]["Base Color"]=value
    with pytest.raises(m.Refused):m.material_intent(a)


def test_source_normal_image_is_copied_and_bound_as_pending_expectation(tmp_path):
    m=module();receipt,side,_,_=packet(tmp_path);data=image_bytes([[[128,128,255]]]);p=tmp_path/"normal.png";p.write_bytes(data)
    side["source_textures"].append({"name":"normal","path":p.name,"sha256":h(data),"bytes":len(data)})
    side["source_materials"]["Skin"]["principled"]["Normal"]={"normal":{"image":h(data),"channel":"Color","uv":"UVMap","colorspace":"Non-Color"},"strength":{"value":1.},"uv":"UVMap"}
    rebind_packet(tmp_path,receipt,side);out=tmp_path/"delivery";result=m.prepare(receipt,out)
    normal=result["materials"]["Skin"]["normal"]
    assert normal["binding_status"]=="UNITY_BINDING_REQUIRED" and (out/normal["file"]).read_bytes()==data
    assert "normal_map" not in result["unity_manifest_proposal"]["material_overrides"][0]
