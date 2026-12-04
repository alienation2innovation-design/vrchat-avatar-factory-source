"""Explicit source-floor placement, host contract only; Unity tests are separate."""
import copy
import hashlib
import importlib
import json
from pathlib import Path

import pytest

from factory.avatar import manifest as M

REPO = Path(__file__).resolve().parents[3]


def module():
    assert importlib.util.find_spec('factory.avatar.source_placement'), 'source placement validator missing'
    return importlib.import_module('factory.avatar.source_placement')


def write(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def packet(tmp_path):
    (tmp_path/'schema').mkdir()
    (tmp_path/'schema'/M.SCHEMA_FILE).write_bytes((REPO/'schema'/M.SCHEMA_FILE).read_bytes())
    (tmp_path/'manifests').mkdir()
    (tmp_path/'project/Assets').mkdir(parents=True)
    (tmp_path/'source.fbx').write_bytes(b'explicit synthetic FBX identity')
    record = dict(schema='af-source-sole-plane/1', avatar_id='relay',
        source_fbx_sha256=hashlib.sha256((tmp_path/'source.fbx').read_bytes()).hexdigest(),
        coordinate_frame='UNITY_IMPORTED_MODEL_LOCAL_METERS', method='NEUTRAL_MESH_SOLE_VERTICES',
        sole_y=-1., supports=[dict(side='Left',renderer='Body',position=[.1,-1.,0.]),
                              dict(side='Right',renderer='Body',position=[-.1,-.999,0.])])
    doc = dict(manifest_version='0.1.0',avatar=dict(id='relay',name='Relay'),
        unity=dict(project='project',source_placement=dict(measurement=dict(path='sole.json',
        sha256=write(tmp_path/'sole.json',record)),translation=[0.,1.,0.])),
        source_assets=dict(fbx='source.fbx'))
    return tmp_path, doc, record


def test_legacy_manifest_does_not_acquire_placement(packet):
    root,doc,_=packet;del doc['unity']['source_placement']
    assert module().validate(doc,root) is None


def test_actual_manifest_loader_accepts_bound_opt_in(packet):
    root,doc,_=packet;p=root/'manifests/relay.json';write(p,doc)
    assert M.load(p,root)['unity']['source_placement']==doc['unity']['source_placement']


def test_relative_and_absolute_measurement_paths_are_equivalent(packet):
    root,doc,_=packet;m=module();a=m.validate(doc,root)
    doc['unity']['source_placement']['measurement']['path']=str(root/'sole.json')
    assert m.validate(doc,root)==a


@pytest.mark.parametrize('damage',['hash','fbx','identity','frame','method','sole','nan','inf',
    'side','duplicate','same_point','path','extra','position','bool','missing'])
def test_resealed_bad_measurement_is_refused(packet,damage):
    root,doc,r=packet;m=module()
    if damage=='hash':doc['unity']['source_placement']['measurement']['sha256']='0'*64
    elif damage=='fbx':r['source_fbx_sha256']='0'*64
    elif damage=='identity':r['avatar_id']='other'
    elif damage=='frame':r['coordinate_frame']='BLENDER_WORLD'
    elif damage=='method':r['method']='RENDERER_PADDED_BOUNDS'
    elif damage=='sole':r['sole_y']=-.8
    elif damage=='nan':r['sole_y']=float('nan')
    elif damage=='inf':r['supports'][0]['position'][0]=float('inf')
    elif damage=='side':r['supports'][0]['side']='Tail'
    elif damage=='duplicate':r['supports'][1]['side']='Left'
    elif damage=='same_point':r['supports'][1]['position']=r['supports'][0]['position'][:]
    elif damage=='path':r['supports'][0]['renderer']='../Body'
    elif damage=='extra':r['allow_below_floor']=True
    elif damage=='position':r['supports'][0]['position']=[0,0]
    elif damage=='bool':r['sole_y']=False
    elif damage=='missing':del r['supports']
    if damage!='hash':doc['unity']['source_placement']['measurement']['sha256']=write(root/'sole.json',r)
    with pytest.raises(m.PlacementError):m.validate(doc,root)


@pytest.mark.parametrize('translation',[[1.,1.,0.],[0.,.9,0.],[0.,1.,1.],[0.,float('nan'),0.],
    [0,True,0],None,[0,1]])
def test_translation_must_be_exact_declared_vertical_compensation(packet,translation):
    root,doc,_=packet;m=module();doc['unity']['source_placement']['translation']=translation
    with pytest.raises(m.PlacementError):m.validate(doc,root)


def test_source_and_record_mutation_refuse_through_manifest_loader(packet):
    root,doc,_=packet;p=root/'manifests/relay.json';write(p,doc)
    (root/'source.fbx').write_bytes(b'changed export')
    with pytest.raises(M.ManifestError) as e:M.load(p,root)
    assert 'source placement' in str(e.value).lower()


@pytest.mark.parametrize('field',['unknown','measurement_extra','measurement_missing'])
def test_unknown_or_partial_opt_in_never_silently_ignored(packet,field):
    root,doc,_=packet;m=module();p=doc['unity']['source_placement']
    if field=='unknown':p['offset_twice']=True
    elif field=='measurement_extra':p['measurement']['ignore_hash']=True
    else:del p['measurement']['sha256']
    with pytest.raises(m.PlacementError):m.validate(doc,root)


def test_oversized_integer_is_a_clean_refusal(packet):
    root,doc,r=packet;m=module();r['sole_y']=10**1000
    doc['unity']['source_placement']['measurement']['sha256']=write(root/'sole.json',r)
    with pytest.raises(m.PlacementError):m.validate(doc,root)


def test_duplicate_json_key_in_hashed_record_is_refused(packet):
    root,doc,r=packet;m=module()
    raw=json.dumps(r).replace('"sole_y": -1.0', '"sole_y": -1.0, "sole_y": -1.0')
    (root/'sole.json').write_text(raw,encoding='utf-8')
    doc['unity']['source_placement']['measurement']['sha256']=hashlib.sha256((root/'sole.json').read_bytes()).hexdigest()
    with pytest.raises(m.PlacementError,match='duplicate JSON key'):m.validate(doc,root)
