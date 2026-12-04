"""Factory registration/authority controls; files are fixtures, not model proof."""
import copy
import hashlib
import json
from pathlib import Path

import pytest
from factory.avatar import project as P
from factory.qa import functional_hand as H,sourcegate as G


def fixture(root):
    def pin(name):
        p=root/name;p.write_bytes(name.encode())
        return {'path':name,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
    sources=[dict(id=role,kind='3d',authority='unit fixture only',objects={H.face.OBJECT:{}},**pin(role+'.glb')) for role in H.ROLES]
    inputs={role+'_id':role for role in H.ROLES}
    inputs['face_scene']={**pin('face.blend'),'objects':H.OBJECTS.copy()}
    inputs.update({role:pin(role+'.json') for role in H.PINS})
    w={'status':'SCHEDULABLE','region':'hands-digits','derivation':H.DERIVATION,'source_ids':list(H.ROLES),'functional_hand':inputs,'acceptance':copy.deepcopy(H.SETTINGS)}
    return {'schema':P.SCHEMA,'product_id':'relay','lineage_id':'relay-v1','aliases':[],'sources':sources,'writers':{'hands':w}}


def work(root):return P.work_request(fixture(root),'hands',repo_root=root)


def test_registration_consumes_all_sources_and_prepared_pins(tmp_path):
    p=fixture(tmp_path);P.validate(p);w=P.work_request(p,'hands',repo_root=tmp_path)
    assert w['derivation']==H.DERIVATION and w['acceptance']==H.SETTINGS
    assert set(w['construction_source'])=={'schema','operation',*H.ROLES,'face_scene',*H.PINS}
    assert [w['construction_source'][r]['id'] for r in H.ROLES]==list(H.ROLES)


@pytest.mark.record_not_live
@pytest.mark.parametrize('role',[*H.ROLES,'face_scene',*H.PINS])
def test_each_stale_file_refuses_registered_request(tmp_path,role):
    p=fixture(tmp_path)
    src=next((x for x in p['sources'] if x['id']==role),None)
    pin=src or p['writers']['hands']['functional_hand'][role]
    (tmp_path/pin['path']).write_bytes(b'changed')
    with pytest.raises(P.ProjectError):P.work_request(p,'hands',repo_root=tmp_path)


@pytest.mark.parametrize('role',[*H.ROLES,'face_scene',*H.PINS])
@pytest.mark.parametrize('field',['path','sha256','unknown'])
def test_every_pin_field_changes_bound_work_and_difference(tmp_path,role,field):
    a=work(tmp_path);b=copy.deepcopy(a)
    b['construction_source'][role][field]='changed' if field!='sha256' else 'f'*64
    ca=P.canonical_work(a);cb=P.canonical_work(b)
    assert P.work_digest(a)!=P.work_digest(b)
    assert P.first_difference(ca,cb)=='construction_source'


@pytest.mark.parametrize('role',[*H.ROLES,'face_scene'])
def test_every_object_selector_remains_bound(tmp_path,role):
    a=work(tmp_path);b=copy.deepcopy(a);b['construction_source'][role]['objects']=['foreign']
    assert P.work_digest(a)!=P.work_digest(b)
    assert P.first_difference(P.canonical_work(a),P.canonical_work(b))=='construction_source'


def test_all_pin_paths_and_hash_case_normalize_without_mutating_input(tmp_path):
    a=work(tmp_path);b=copy.deepcopy(a)
    for role in (*H.ROLES,'face_scene',*H.PINS):
        b['construction_source'][role]['path']=str(tmp_path/b['construction_source'][role]['path'])
        b['construction_source'][role]['sha256']=b['construction_source'][role]['sha256'].upper()
    assert P.canonical_work(a,repo_root=tmp_path)==P.canonical_work(b,repo_root=tmp_path)
    assert P.work_digest(a,repo_root=tmp_path)==P.work_digest(b,repo_root=tmp_path)
    assert Path(b['construction_source']['face_scene']['path']).is_absolute()


@pytest.mark.parametrize('bad',[None,{},[],42,{'path':42},{'sha256':None},{'objects':False}])
def test_malformed_pin_is_retained_not_replaced_by_legacy_empty_binding(tmp_path,bad):
    a=work(tmp_path);a['construction_source']['face_scene']=bad
    normalized=P.canonical_work(a)
    assert normalized['construction_source']['face_scene']==bad
    with pytest.raises(P.ProjectError):H.shape(normalized['construction_source'])


@pytest.mark.record_not_live
@pytest.mark.parametrize('container',[{'schema':H.SCHEMA},{'source_body':{}},{'face_scene':{}},{'source_hand':{}},{'hand_parameters':{}}])
@pytest.mark.parametrize('derivation',['EXACT_SOURCE_EXTRACTION','READ_ONLY','TARGET_AUTHORING'])
def test_hand_tag_cannot_bypass_through_single_source_derivation(tmp_path,container,derivation):
    job={'derivation':derivation,'construction_source':container}
    with pytest.raises(P.ProjectError):P.canonical_work(job)
    assert G.postflight(job,None,tmp_path)


@pytest.mark.parametrize('derivation',[d for d in P.DERIVATIONS if d!=H.DERIVATION])
def test_unrelated_writer_cannot_smuggle_functional_hand_field(tmp_path,derivation):
    p=fixture(tmp_path);p['writers']['hands']['derivation']=derivation
    with pytest.raises(P.ProjectError,match='functional_hand'):P.work_request(p,'hands',repo_root=tmp_path)
    with pytest.raises(P.ProjectError,match='functional_hand'):P.validate(p)


@pytest.mark.parametrize('field',['source_ids','foreign_product','objects','acceptance','mixed'])
def test_invalid_hand_registration_refuses(tmp_path,field):
    p=fixture(tmp_path);w=p['writers']['hands']
    if field=='source_ids':w['source_ids']=w['source_ids'][:-1]
    elif field=='foreign_product':p['product_id']='lord-z'
    elif field=='objects':w['functional_hand']['face_scene']['objects']=['ForeignBody']
    elif field=='acceptance':w['acceptance']['functional_hand']['normal_error_max']=1
    elif field=='mixed':w['normal_surface']={}
    with pytest.raises(P.ProjectError):P.work_request(p,'hands',repo_root=tmp_path)


@pytest.mark.record_not_live
def test_acceptance_boolean_type_cannot_disappear_from_first_difference(tmp_path):
    a=work(tmp_path);b=copy.deepcopy(a);b['acceptance']['functional_hand']['diagnostic_only']=1
    assert P.work_digest(a)!=P.work_digest(b)
    assert P.first_difference(P.canonical_work(a),P.canonical_work(b))=='acceptance'
    with pytest.raises(P.ProjectError):H.acceptance(b['acceptance'])


def test_sourcegate_dispatches_exact_hand_operation(monkeypatch,tmp_path):
    w=work(tmp_path);calls=[]
    def postflight(job,receipt,staging,started):
        calls.append((job,receipt,staging,started));return ['observed delegate refusal']
    monkeypatch.setattr(H,'postflight',postflight)
    assert G.postflight(w,{'unit':True},tmp_path,started=123)==['observed delegate refusal']
    assert calls==[(w,{'unit':True},tmp_path,123)]


@pytest.mark.record_not_live
def test_real_package_stamp_and_launch_expectations_bind_all_hand_inputs(tmp_path):
    from factory.chronicle import iteration as IT
    p=fixture(tmp_path)
    path=P.package_path(tmp_path,'relay');path.parent.mkdir(parents=True)
    path.write_text(json.dumps(p),encoding='utf-8')
    face=p['writers']['hands']['functional_hand']['face_scene']
    job={'avatar_id':'relay','lineage_id':'relay-v1','action':'hands',
         'subject':{'path':face['path'],'sha256':face['sha256']}}
    stamped=IT.stamp_work(tmp_path,job)
    expected=IT.job_expectations(tmp_path,stamped)
    assert expected['source_sha256']==face['sha256']
    assert expected['work']['construction_source']==stamped['construction_source']
    forged=copy.deepcopy(stamped)
    forged['construction_source']['target_hand']['objects']=['other-primitive']
    with pytest.raises(IT.IterationError,match='construction_source'):
        IT.job_expectations(tmp_path,forged)
    with pytest.raises(IT.IterationError,match='construction_source'):
        IT.stamp_work(tmp_path,forged)
    (tmp_path/'hand_parameters.json').write_bytes(b'changed after job stamp')
    with pytest.raises(IT.IterationError,match='hand_parameters changed'):
        IT.job_expectations(tmp_path,stamped)
