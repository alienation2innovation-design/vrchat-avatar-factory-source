import copy
import hashlib
import json
from pathlib import Path

import pytest
from factory.avatar import project as P

D='FUNCTIONAL_FACE_PREPARATION'

def module():
    from factory.qa import functional_face
    return functional_face

def bound():
    return dict(schema='af-relay-face-sources/1',operation='FUNCTIONAL_FACE_PREPARE',
        source=dict(id='source',path='source.glb',sha256='a'*64,objects=['node-0.mesh-0.primitive-0']),
        target=dict(id='target',path='target.glb',sha256='b'*64,objects=['node-0.mesh-0.primitive-0']),
        parameters=dict(path='parameters.json',sha256='c'*64))

def test_face_binding_and_all_unknown_fields_survive_authority_digest():
    work=dict(region='face',derivation=D,construction_source=bound(),acceptance={'functional_face':dict(diagnostic_only=True,preserve_neutral_exterior=True,normal_error_max=.0002)})
    module().shape(work['construction_source']);module().acceptance(work['acceptance'])
    for field in ('source','target','parameters'):
        other=copy.deepcopy(work);other['construction_source'][field]['sha256']='d'*64
        assert P.work_digest(other)!=P.work_digest(work)
    other=copy.deepcopy(work);other['construction_source']['hidden_operation']='replace-body'
    assert P.work_digest(other)!=P.work_digest(work)
    with pytest.raises(P.ProjectError):module().shape(other['construction_source'])

@pytest.mark.parametrize('mutation',['same_source','missing_parameters','missing_hash','other_objects','extra_parameter','extra_operation'])
def test_bad_face_sources_refuse(mutation):
    b=bound()
    if mutation=='same_source':b['target']=copy.deepcopy(b['source'])
    if mutation=='missing_parameters':b.pop('parameters')
    if mutation=='missing_hash':b['parameters'].pop('sha256')
    if mutation=='other_objects':b['target']['objects']=['wrong']
    if mutation=='extra_parameter':b['parameters']['relax']=True
    if mutation=='extra_operation':b['extra']='overwrite'
    with pytest.raises(P.ProjectError):module().shape(b)

def test_face_container_cannot_hide_under_old_geometry_derivation():
    with pytest.raises(P.ProjectError):P.canonical_work(dict(derivation='EXACT_SOURCE_EXTRACTION',construction_source=bound()))

@pytest.mark.parametrize('bad',[None,{}, {'functional_face':{'diagnostic_only':False,'preserve_neutral_exterior':True,'normal_error_max':.0002}}, {'functional_face':{'diagnostic_only':True,'preserve_neutral_exterior':True,'normal_error_max':.5}}])
def test_face_authority_never_relaxes_preservation(bad):
    with pytest.raises(P.ProjectError):module().acceptance(bad)

def test_face_postflight_rejects_missing_receipt(tmp_path):
    from factory.qa.sourcegate import postflight
    assert postflight(dict(derivation=D,construction_source=bound(),acceptance={'functional_face':dict(diagnostic_only=True,preserve_neutral_exterior=True,normal_error_max=.0002)}),None,tmp_path)


def material_graph():
    nodes=[dict(name='Shader',type='BSDF_PRINCIPLED',inputs={'Alpha':1.}),dict(name='Output',type='OUTPUT_MATERIAL'),dict(name='Split',type='SEPARATE_COLOR',mode='RGB'),
           dict(name='Base',type='TEX_IMAGE',image={'sha256':'a'*64,'colorspace':'sRGB'},interpolation='Linear',extension='REPEAT'),
           dict(name='MR',type='TEX_IMAGE',image={'sha256':'b'*64,'colorspace':'Non-Color'},interpolation='Linear',extension='REPEAT')]
    links=[['Base','Color','Shader','Base Color'],['MR','Color','Split','Color'],['Split','Blue','Shader','Metallic'],['Split','Green','Shader','Roughness'],['Shader','BSDF','Output','Surface']]
    return [dict(nodes=nodes,links=links,images=[n['image'] for n in nodes if 'image'in n])]

@pytest.mark.parametrize('damage',['none','link','channel','color_space','alpha','normal','sampling'])
def test_face_original_material_routes_are_preserved(damage):
    original=material_graph();m=original[0]
    if damage=='link':m['links'].pop(0)
    if damage=='channel':m['links'][2][1]='Red'
    if damage=='color_space':m['nodes'][4]['image']['colorspace']='sRGB'
    if damage=='alpha':m['nodes'][0]['inputs']['Alpha']=.3
    if damage=='normal':m['links'].append(['MR','Color','Shader','Normal'])
    if damage=='sampling':m['nodes'][3]['interpolation']='Closest'
    target={'material_roles':{'base_color':'a'*64,'metallic_roughness':'b'*64}}
    if damage=='none':module().validate_original_material(original,target)
    else:
        with pytest.raises(P.ProjectError):module().validate_original_material(original,target)
