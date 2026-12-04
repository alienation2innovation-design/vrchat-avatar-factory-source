"""Relay format-only export: identity, correspondence and refusal controls."""
import copy
import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def module():
    name = "blender_scripts.authoring.relay_export"
    assert importlib.util.find_spec(name) is not None, "Relay exporter is missing"
    return importlib.import_module(name)


def mesh():
    return {"positions": [[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[9.,9.,9.]],
      "faces": [[0,1,2]], "normals": [[[0.,0.,1.]]*3],
      "uv": {"UVMap": [[[0.,0.],[1.,0.],[0.,1.]]]},
      "face_materials": ["Skin"], "parent": ["Rig","OBJECT", ""],
      "shapes": {"vrc.v_aa": [[0.,0.,0.],[0.,0.,0.],[0.,0.,.1],[0.,0.,0.]]},
      "weights": {"Head": [1.,1.,1.,1.]}}


def test_source_self_is_measured_not_literal_green():
    row=module().compare_mesh("Body",mesh(),mesh(),minimum_samples=1)
    assert row["samples"]["candidate_to_source_mm"] == [0.,0.,0.,0.]
    assert row["mapping"]["source_unused_vertices"] == 1
    assert row["mapping"]["source_face_ids"] == [0]


def test_unused_rows_compaction_and_cyclic_triangle_rotation_preserve_corners():
    a=mesh();b=copy.deepcopy(a)
    b["positions"]=[a["positions"][i] for i in [2,0,1]];b["faces"]=[[0,1,2]]
    b["shapes"]={k:[v[i] for i in [2,0,1]] for k,v in a["shapes"].items()}
    b["weights"]={"Head":[1.,1.,1.]}
    b["uv"]={"UVMap":[[a["uv"]["UVMap"][0][i] for i in [2,0,1]]]}
    row=module().compare_mesh("Body",a,b,minimum_samples=1)
    assert row["mapping"]["source_face_ids"]==[0]
    assert row["mapping"]["source_corner_offsets"]==[2]
    assert row["candidate_vertex_count"] == 3


@pytest.mark.parametrize("change",["position","shape","normal","uv","material","weight","winding","parent","lost_shape","nonfinite"])
def test_roundtrip_refuses_changed_visible_data(change):
    b=mesh()
    if change=="position":b["positions"][1][0]+=.01
    if change=="shape":b["shapes"]["vrc.v_aa"][2][2]=.2
    if change=="normal":b["normals"]=[[[1.,0.,0.]]*3]
    if change=="uv":b["uv"]["UVMap"][0][1]=[.5,0.]
    if change=="material":b["face_materials"]=["Other"]
    if change=="weight":b["weights"]["Head"][1]=.5
    if change=="winding":b["faces"]=[[0,2,1]]
    if change=="parent":b["parent"][0]="OtherRig"
    if change=="lost_shape":b["shapes"]={}
    if change=="nonfinite":b["positions"][0][0]=float("nan")
    with pytest.raises(module().Refused):module().compare_mesh("Body",mesh(),b,minimum_samples=1)


def test_duplicate_source_surface_is_ambiguous_not_guessed():
    a=mesh();a["faces"]*=2;a["normals"]*=2;a["face_materials"]*=2;a["uv"]["UVMap"]*=2
    with pytest.raises(module().Refused,match="ambiguous"):
        module().compare_mesh("Body",a,a,minimum_samples=1)


def test_nearby_distinct_source_positions_do_not_silently_merge():
    a=mesh();a["positions"][1]=[.0000005,0.,0.]
    with pytest.raises(module().Refused,match="ambiguous"):
        module().compare_mesh("Body",a,a,minimum_samples=1)


def test_bone_rest_orientation_parent_and_inventory_are_checked():
    m=module();a={"Head":{"parent":None,"matrix":np.eye(4).tolist()}}
    assert m.compare_bones(a,a)["max_matrix_error"]==0
    for b in [{}, {"Head":{"parent":"Other","matrix":np.eye(4).tolist()}},
              {"Head":{"parent":None,"matrix":np.diag([1.,-1.,-1.,1.]).tolist()}}]:
        with pytest.raises(m.Refused):m.compare_bones(a,b)


def test_export_settings_reuse_does_not_import_lord_z_pointer(monkeypatch):
    monkeypatch.setenv("LB_CANDIDATE_MASTER","missing-and-must-not-be-read.blend")
    settings=module().export_settings()
    assert settings["add_leaf_bones"] is False
    assert settings["bake_anim"] is False
    assert settings["use_mesh_modifiers"] is False
    assert settings["object_types"] == {"ARMATURE","MESH"}


def fixture(tmp_path):
    m=module();source=tmp_path/"rigged.blend";source.write_bytes(b"bound blend fixture")
    report=tmp_path/"rig-report.json";report.write_text(json.dumps({"schema":"af-relay-rig-report/1","product":"relay","lineage_id":"relay-v1","saved_reload_verified":True,"original_materials_unchanged":True,"weights":{"meshes":{"Body":{}}},"status":"RIG_BASELINE_FOR_INSPECTION"}))
    pin=lambda p:{"path":str(p),"sha256":m.sha(p)}
    receipt=tmp_path/"rig-receipt.json";receipt.write_text(json.dumps({"schema":"af-relay-rig-receipt/1","candidate":pin(source),"rig_report":pin(report),"status":"RIG_BASELINE_FOR_INSPECTION"}))
    profile={"schema":"af-relay-export-profile/1","product":"relay","lineage_id":"relay-v1","input_scene":pin(source),"rig_receipt":pin(receipt),"rig_report":pin(report),"armature":"Rig","meshes":{"Body":["vrc.v_aa"]},"images":{}}
    pp=tmp_path/"profile.json";pp.write_text(json.dumps(profile))
    job={"avatar_id":"relay","lineage_id":"relay-v1","action":"export","operation_id":"fixture-export","derivation":"EXACT_SOURCE_EXTRACTION","staging":str(tmp_path/"fresh"),"receipt":str(tmp_path/"fresh/receipt.json"),"construction_source":{"id":"rig","path":str(source),"sha256":m.sha(source),"objects":["Body"],"appearance_sources":[]},"acceptance":{"correspondence":{"meaning":"Measured FBX round-trip surface distance","candidate_to_source":{"p99_mm":.001,"max_mm":.002},"source_to_candidate":{"p99_mm":.001,"max_mm":.002},"min_face_interior_samples":1},"export_profile":pin(pp)}}
    jp=tmp_path/"job.json";jp.write_text(json.dumps(job))
    return job,jp,profile,pp


def test_bound_rig_input_and_fresh_output(tmp_path):
    job,jp,_,_=fixture(tmp_path);loaded=module().load_inputs(job,jp,tmp_path)
    assert loaded["paths"]["candidate"].name=="relay.fbx"
    assert not loaded["paths"]["root"].exists()


@pytest.mark.parametrize("change",["source","receipt","profile","job","staging","objects","derivation"])
def test_wrong_binding_or_existing_output_refused(tmp_path,change):
    m=module();job,jp,profile,pp=fixture(tmp_path)
    if change=="source":Path(profile["input_scene"]["path"]).write_bytes(b"different")
    if change=="receipt":Path(profile["rig_receipt"]["path"]).write_text("{}")
    if change=="profile":pp.write_text("{}")
    if change=="job":jp.write_text("{}")
    if change=="staging":Path(job["staging"]).mkdir()
    if change=="objects":job["construction_source"]["objects"]=["Other"];jp.write_text(json.dumps(job))
    if change=="derivation":job["derivation"]="READ_ONLY";jp.write_text(json.dumps(job))
    with pytest.raises(m.Refused):m.load_inputs(job,jp,tmp_path)


def test_run_cannot_mutate_without_inherited_launcher_lease(tmp_path,monkeypatch):
    job,jp,_,_=fixture(tmp_path)
    monkeypatch.delenv("AF_BLENDER_TRANSACTION",raising=False)
    from factory.supervisor.lease import LeaseError
    with pytest.raises(LeaseError):module().run(job,jp,repo_root=tmp_path)
    assert not Path(job["staging"]).exists()


def test_source_postflight_measures_actual_export_binding(tmp_path):
    m=module();job,jp,_,_=fixture(tmp_path);inputs=m.load_inputs(job,jp,tmp_path)
    inputs["paths"]["root"].mkdir();inputs["paths"]["candidate"].write_bytes(b"synthetic FBX identity only; no Blender proof")
    rows={"Body":m.compare_mesh("Body",mesh(),mesh(),1)}
    receipt=m.write_evidence(job,inputs,rows,{"status":"SYNTHETIC_FIXTURE"})
    from factory.qa.sourcegate import postflight
    assert postflight(job,receipt,inputs["paths"]["root"]) == []
    inputs["paths"]["candidate"].write_bytes(b"changed")
    assert postflight(job,receipt,inputs["paths"]["root"])


def test_no_receipt_when_bound_source_changes_after_measurement(tmp_path):
    m=module();job,jp,_,_=fixture(tmp_path);inputs=m.load_inputs(job,jp,tmp_path)
    inputs["paths"]["root"].mkdir();inputs["paths"]["candidate"].write_bytes(b"fixture")
    inputs["source"].write_bytes(b"tampered")
    with pytest.raises(m.Refused,match="changed"):
        m.write_evidence(job,inputs,{"Body":m.compare_mesh("Body",mesh(),mesh(),1)},{"status":"SYNTHETIC"})
    assert not inputs["paths"]["receipt"].exists()


def test_stamped_job_must_match_launcher_before_import_or_mutation(tmp_path,monkeypatch):
    m=module();job,jp,_,_=fixture(tmp_path)
    monkeypatch.setenv("AF_BLENDER_TRANSACTION","test-only-unverified-token")
    monkeypatch.setenv("AF_TRANSACTION_SOURCE",str(tmp_path/"wrong-job.json"))
    with pytest.raises(m.Refused,match="stamped job"):
        m.run(job,jp,repo_root=tmp_path)
    assert not Path(job["staging"]).exists()


def material_fixture():
    from types import SimpleNamespace as N
    def scalar(value):return N(is_linked=False,default_value=value)
    shader=N(type="BSDF_PRINCIPLED",inputs={k:scalar(0.) for k in
        ("Base Color","Metallic","Roughness","Normal","Alpha","Emission Color","Emission Strength")})
    image=N(source="FILE",is_dirty=False,packed_file=N(data=b"same PNG bytes"),colorspace_settings=N(name="sRGB"))
    texture=N(type="TEX_IMAGE",image=image,projection="FLAT",extension="REPEAT",interpolation="Linear",inputs={"Vector":scalar((0,0,0))})
    shader.inputs["Base Color"]=N(is_linked=True,links=[N(from_node=texture,from_socket=N(name="Color"))])
    output=N(type="OUTPUT_MATERIAL",is_active_output=True,inputs={"Surface":N(is_linked=True,links=[N(from_node=shader)])})
    return N(use_nodes=True,animation_data=None,use_backface_culling=False,node_tree=N(nodes=[shader,texture,output])),texture


def test_material_colorspace_is_bound_not_just_same_image_bytes():
    m=module();mat,texture=material_fixture();a=m._material(mat)
    texture.image.colorspace_settings.name="Non-Color"
    b=m._material(mat)
    assert not m._same_material(a,b), "Same file interpreted in a different colorspace changes appearance"


def test_unsupported_sampler_refuses_not_approximated():
    m=module();mat,texture=material_fixture();texture.extension="CLIP"
    with pytest.raises(m.Refused,match="sampler"):m._material(mat)


def test_material_image_and_normal_route_changes_are_detected():
    m=module();mat,texture=material_fixture();a=m._material(mat)
    texture.image.packed_file.data=b"different PNG bytes"
    assert not m._same_material(a,m._material(mat))


def test_split_render_vertex_is_matched_per_corner_without_losing_uv_seam():
    a=mesh();a["positions"]=[[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[1.,1.,0.]]
    a["faces"]=[[0,1,2],[1,3,2]];a["normals"]=[[[0.,0.,1.]]*3]*2
    a["uv"]={"UVMap":[[[0.,0.],[.5,0.],[0.,.5]],[[.6,.6],[1.,1.],[.6,1.]]]}
    a["face_materials"]=["Skin"]*2;a["shapes"]={};a["weights"]={"Head":[1.]*4}
    b=copy.deepcopy(a);b["positions"]=[a["positions"][i] for i in [0,1,2,1,3,2]]
    b["faces"]=[[0,1,2],[3,4,5]];b["weights"]={"Head":[1.]*6}
    row=module().compare_mesh("Body",a,b,1)
    assert row["mapping"]["source_face_ids"]==[0,1]
    b["uv"]["UVMap"][1][0]=[.5,0.]
    with pytest.raises(module().Refused,match="uv"):
        module().compare_mesh("Body",a,b,1)


def test_other_principled_inputs_and_culling_are_not_silently_dropped():
    from types import SimpleNamespace as N
    m=module();mat,_=material_fixture();shader=mat.node_tree.nodes[0]
    mat.use_backface_culling=False
    shader.inputs["Subsurface Weight"]=N(is_linked=False,default_value=.2)
    a=m._material(mat)
    shader.inputs["Subsurface Weight"].default_value=0.
    assert not m._same_material(a,m._material(mat))
    shader.inputs["Subsurface Weight"].default_value=.2
    mat.use_backface_culling=True
    assert not m._same_material(a,m._material(mat))


def test_sidecar_profile_is_explicit_new_schema_not_legacy_escape(tmp_path):
    m=module();job,jp,profile,pp=fixture(tmp_path)
    profile["material_delivery"]="SOURCE_SIDECAR"
    pp.write_text(json.dumps(profile));job["acceptance"]["export_profile"]["sha256"]=m.sha(pp);jp.write_text(json.dumps(job))
    with pytest.raises(m.Refused):m.load_inputs(job,jp,tmp_path)
    profile["schema"]="af-relay-export-profile/2";pp.write_text(json.dumps(profile));job["acceptance"]["export_profile"]["sha256"]=m.sha(pp);jp.write_text(json.dumps(job))
    assert m.load_inputs(job,jp,tmp_path)["profile"]["material_delivery"]=="SOURCE_SIDECAR"


def test_material_delivery_keeps_fbx_observation_and_source_intent_separate():
    m=module();mat,_=material_fixture();before={"Skin":m._material(mat)}
    after=copy.deepcopy(before);after["Skin"]["backface_culling"]=True
    with pytest.raises(m.Refused):m.check_material_roundtrip({"schema":"af-relay-export-profile/1"},before,after,{"A":"a"},{})
    result=m.check_material_roundtrip({"schema":"af-relay-export-profile/2","material_delivery":"SOURCE_SIDECAR"},before,after,{"A":"a"},{})
    assert result["fbx_graph_equal"] is False
    assert result["unity_readback"]=="REQUIRED_NOT_RUN"
    assert result["source_materials"]==before and result["fbx_observed_materials"]==after


def test_sidecar_never_permits_changed_per_face_material_or_slot_order():
    m=module();a=mesh();a["material_slots"]=["Skin","Unused"];b=copy.deepcopy(a);b["material_slots"].reverse()
    with pytest.raises(m.Refused,match="slot"):m.compare_mesh("Body",a,b,1)


def test_linked_displacement_cannot_be_lost_into_material_sidecar():
    from types import SimpleNamespace as N
    m=module();mat,_=material_fixture();mat.node_tree.nodes[-1].inputs["Displacement"]=N(is_linked=True)
    with pytest.raises(m.Refused,match="Displacement"):m._material(mat)


def blink_coordinates():
    return {n:np.asarray(mesh()['positions'],np.float32)+[0,0,w/1000] for w,n in
            ((25,'AF_Blink_025'),(50,'AF_Blink_050'),(75,'AF_Blink_075'),(100,'Blink'))}


def blink_fixture(tmp_path):
    from factory.dcc import relay_blink_frames as B
    m=module();job,jp,p,pp=fixture(tmp_path);p.update(schema='af-relay-export-profile/3',material_delivery='SOURCE_SIDECAR',blink_frame_contract=B.bind(blink_coordinates()))
    p['meshes']={'Relay_Body':list(B.NAMES)};job['construction_source']['objects']=['Relay_Body']
    rp=Path(p['rig_report']['path']);r=json.loads(rp.read_text());r.update(weights={'meshes':{'Relay_Body':{}}},blink_frame_contract=p['blink_frame_contract']);rp.write_text(json.dumps(r));p['rig_report']['sha256']=m.sha(rp)
    rc=Path(p['rig_receipt']['path']);c=json.loads(rc.read_text());c['rig_report']=p['rig_report'];rc.write_text(json.dumps(c));p['rig_receipt']['sha256']=m.sha(rc)
    pp.write_text(json.dumps(p));job['acceptance']['export_profile']['sha256']=m.sha(pp);jp.write_text(json.dumps(job))
    return job,jp,p,pp


def test_blink_profile_requires_exact_rig_report_and_all_frames(tmp_path):
    m=module();job,jp,p,pp=blink_fixture(tmp_path)
    assert m.load_inputs(job,jp,tmp_path)['profile']['blink_frame_contract']==p['blink_frame_contract']
    p['blink_frame_contract']['frames'][0]['coordinate_sha256']='a'*64
    pp.write_text(json.dumps(p));job['acceptance']['export_profile']['sha256']=m.sha(pp);jp.write_text(json.dumps(job))
    with pytest.raises(m.Refused):m.load_inputs(job,jp,tmp_path)


def test_blink_helpers_cannot_hide_on_a_second_export_mesh(tmp_path):
    m=module();_,_,p,_=blink_fixture(tmp_path)
    with pytest.raises(m.Refused):
        m.verify_blink_source(p,{'Relay_Body':blink_coordinates(),'Other':blink_coordinates()})


@pytest.mark.parametrize('damage',['missing','source_hash','runtime','legacy'])
def test_blink_source_arrays_are_checked_before_export(tmp_path,damage):
    m=module();_,_,p,_=blink_fixture(tmp_path);coords=blink_coordinates()
    if damage=='missing':coords.pop('AF_Blink_050')
    elif damage=='source_hash':coords['AF_Blink_050'][0,0]+=.1
    elif damage=='runtime':p['blink_frame_contract']['runtime_binding']='WORKING'
    else:p={'schema':'af-relay-export-profile/2'}
    with pytest.raises(RuntimeError):m.verify_blink_source(p,{'Relay_Body':coords})


def test_all_blink_deltas_survive_real_correspondence_not_source_index_hashes():
    m=module();a=mesh();a['shapes']={n:(v-np.asarray(a['positions'])).tolist() for n,v in blink_coordinates().items()}
    b=copy.deepcopy(a);order=[2,0,1];b['positions']=[a['positions'][i] for i in order];b['faces']=[[0,1,2]]
    b['shapes']={n:[v[i][:] for i in order] for n,v in a['shapes'].items()};b['weights']={'Head':[1.]*3}
    b['uv']={'UVMap':[[a['uv']['UVMap'][0][i] for i in order]]}
    row=m.compare_mesh('Relay_Body',a,b,1)
    assert all(row['max_component_errors']['shape:'+n]==0 for n in a['shapes'])
    b['shapes']['AF_Blink_050'][1][0]+=.01
    with pytest.raises(m.Refused,match='AF_Blink_050'):m.compare_mesh('Relay_Body',a,b,1)


def test_blink_evaluated_normal_difference_is_reported_not_falsely_preserved():
    m=module();a=mesh();a['shape_normals']={'Blink':a['normals']};b=copy.deepcopy(a)
    b['shape_normals']['Blink']=[[[1.,0,0]]*3]
    row=m.compare_mesh('Relay_Body',a,b,1)
    assert row['evaluated_shape_normals']['max_component_errors']['Blink']==1.
    assert row['evaluated_shape_normals']['authored_fbx_shape_normal_deltas']=='NOT_PRESERVED_BY_PINNED_EXPORTER'


def test_actual_rig_weight_report_inventory_is_compatible_with_export(tmp_path):
    from blender_scripts.authoring import relay_rig as R
    m=module();job,jp,p,pp=fixture(tmp_path);rp=Path(p['rig_report']['path']);r=json.loads(rp.read_text())
    r['weights']=R.weight_report({'Body':(np.ones((4,1)),['Head'])},{'Head'})
    rp.write_text(json.dumps(r));p['rig_report']['sha256']=m.sha(rp)
    rc=Path(p['rig_receipt']['path']);receipt=json.loads(rc.read_text());receipt['rig_report']=p['rig_report'];rc.write_text(json.dumps(receipt));p['rig_receipt']['sha256']=m.sha(rc)
    pp.write_text(json.dumps(p));job['acceptance']['export_profile']['sha256']=m.sha(pp);jp.write_text(json.dumps(job))
    assert m.load_inputs(job,jp,tmp_path)['profile']['meshes']==p['meshes']


@pytest.mark.parametrize('broken',[False,True])
def test_evaluated_blink_normals_restore_neutral_after_measurement_or_failure(broken):
    from types import SimpleNamespace as N
    m=module();key=N(value=0.);cleared=[];updates=[]
    def get_mesh(**kwargs):
        assert key.value==1.
        return N(polygons=[N(vertices=[0,2,1] if broken else [0,1,2],loop_indices=[0,1,2])],
                 corner_normals=[N(vector=[0,1,0]) for _ in range(3)])
    evaluated=N(to_mesh=get_mesh,to_mesh_clear=lambda:cleared.append(True))
    obj=N(data=N(shape_keys=N(key_blocks={'Blink':key})),evaluated_get=lambda dep:evaluated)
    bpy=N(context=N(view_layer=N(update=lambda:updates.append(key.value)),evaluated_depsgraph_get=lambda:'synthetic-dependency-graph'))
    if broken:
        with pytest.raises(m.Refused,match='topology'):m._evaluated_frame_normals(bpy,obj,['Blink'],np.eye(3),np.array([[0,1,2]]))
    else:assert m._evaluated_frame_normals(bpy,obj,['Blink'],np.eye(3),np.array([[0,1,2]]))=={'Blink':[[[0.,1.,0.]]*3]}
    assert key.value==0. and updates==[1.,0.] and cleared==[True]
