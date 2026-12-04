"""Hash-chain/transport controls; opaque synthetic FBX/Blend are not app proof."""
import copy
import hashlib
import importlib
import json
from pathlib import Path

import pytest
from factory.avatar import manifest as M, bridge

REPO=Path(__file__).resolve().parents[3]

def module():
    return importlib.import_module('factory.avatar.relay_blink')

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,value):
    p.write_text(json.dumps(value),encoding='utf-8');return {'path':str(p),'sha256':sha(p)}

@pytest.fixture
def packet(tmp_path):
    r=tmp_path
    (r/'schema').mkdir();(r/'schema'/M.SCHEMA_FILE).write_bytes((REPO/'schema'/M.SCHEMA_FILE).read_bytes())
    (r/'manifests').mkdir();(r/'project/Assets').mkdir(parents=True)
    for n in ('source.fbx','rigged.blend'):(r/n).write_bytes(('synthetic '+n).encode())
    pin=lambda n:{'path':str(r/n),'sha256':sha(r/n)}
    contract=dict(schema='af-relay-blink-frames/1',mesh='Relay_Body',final_shape='Blink',coordinate_encoding='BLENDER_LOCAL_FLOAT32_POSITIONS',
        frames=[dict(weight=w,source_shape=n,coordinate_sha256=str(i)*64) for i,(w,n) in enumerate(zip((25,50,75,100),('AF_Blink_025','AF_Blink_050','AF_Blink_075','Blink')),1)],runtime_binding='NOT_BOUND',acceptance_gate=False)
    docs={}
    docs['rig-profile.json']=dict(schema='af-relay-rig-profile/2',product='relay',lineage_id='relay-v1',blink_frame_contract=contract)
    docs['rig-report.json']=dict(schema='af-relay-rig-report/1',product='relay',lineage_id='relay-v1',saved_reload_verified=True,original_materials_unchanged=True,blink_frame_contract=contract)
    def seal():
        write(r/'rig-profile.json',docs['rig-profile.json']);write(r/'rig-report.json',docs['rig-report.json'])
        rp=docs.setdefault('rig-proof.json',dict(schema='af-source-consumption-proof/1',operation_id='rig-op',action='rig',candidate=pin('rigged.blend')))
        rp['diagnostics']={'report':pin('rig-report.json'),'rig_profile_sha256':pin('rig-profile.json')['sha256']};write(r/'rig-proof.json',rp)
        rr=docs.setdefault('rig-receipt.json',dict(schema='af-relay-rig-receipt/1',operation_id='rig-op',action='rig',candidate=pin('rigged.blend'),status='RIG_BASELINE_FOR_INSPECTION',acceptance_gate=False))
        rr.update(rig_report=pin('rig-report.json'),rig_profile=pin('rig-profile.json'),source_consumption={'proof':pin('rig-proof.json')});write(r/'rig-receipt.json',rr)
        p=docs.setdefault('profile.json',dict(schema='af-relay-export-profile/3',product='relay',lineage_id='relay-v1',input_scene=pin('rigged.blend'),material_delivery='SOURCE_SIDECAR',meshes={'Relay_Body':['AF_Blink_025','AF_Blink_050','AF_Blink_075','Blink']},blink_frame_contract=contract))
        p.update(rig_receipt=pin('rig-receipt.json'),rig_report=pin('rig-report.json'));write(r/'profile.json',p)
        e=docs.setdefault('report.json',dict(schema='af-relay-export-report/2',product='relay',lineage_id='relay-v1',status='FBX_GEOMETRY_VERIFIED_MATERIAL_DELIVERY_PENDING',acceptance_gate=False,geometry_round_trip_clean=True,source_blend=str(r/'rigged.blend'),source_sha256=sha(r/'rigged.blend'),export={**pin('source.fbx'),'bytes':(r/'source.fbx').stat().st_size},blink_frame_contract=contract,
            blink_frame_export=dict(source_scene=pin('rigged.blend'),coordinate_verification='BIJECTIVE_ORIENTED_RENDERED_CORNERS_AND_WORLD_DELTAS',runtime_binding='NOT_BOUND',acceptance_gate=False,fbx_observed_local_coordinate_sha256={x['source_shape']:x['coordinate_sha256'] for x in contract['frames']})))
        e.update(export_profile=pin('profile.json'),rig_report=pin('rig-report.json'),blink_frame_source={'report':pin('rig-report.json'),'json_pointer':'/blink_frame_contract'});write(r/'report.json',e)
        proof=docs.setdefault('proof.json',dict(schema='af-source-consumption-proof/1',operation_id='export-op',action='export',candidate=pin('source.fbx')))
        proof['diagnostics']={'export_report':pin('report.json'),'source_postflight_sha256':sha(r/'rigged.blend')};write(r/'proof.json',proof)
        receipt=docs.setdefault('receipt.json',dict(schema='af-relay-export-receipt/1',operation_id='export-op',action='export',candidate=pin('source.fbx'),status='FBX_GEOMETRY_VERIFIED_MATERIAL_DELIVERY_PENDING',acceptance_gate=False))
        receipt.update(export_report=pin('report.json'),source_consumption={'proof':pin('proof.json')});write(r/'receipt.json',receipt)
        doc['unity']['relay_blink_frames']['export_receipt']=pin('receipt.json')
    doc=dict(manifest_version='0.1.0',avatar={'id':'relay','name':'Relay'},source_assets={'fbx':str(r/'source.fbx')},unity={'project':'project','relay_blink_frames':{'renderer':'Relay_Body','output_mesh_asset':'Assets/AvatarFactory/Derived/RelayBlink/relay/blink.asset'}},descriptor={'eye_look':{'enabled':True,'eyelid_type':'Blendshapes','eyelids_mesh':'Relay_Body','blink_blend_shape':'Blink'}})
    seal();return r,doc,docs,seal

def test_legacy_is_noop(packet):
    r,d,_,_=packet;del d['unity']['relay_blink_frames'];assert module().validate(d,r) is None

def test_real_manifest_loader_accepts_and_binding_is_derived(packet):
    r,d,_,_=packet;p=r/'manifests/relay.json';write(p,d)
    loaded=M.load(p,r);b=module().validate(loaded,r)
    assert b['source_contract']['frames'][1]['source_shape']=='AF_Blink_050'
    assert len(b['files'])==10 and len(b['digest'])==64
    assert 'relay_blink_binding' not in loaded

@pytest.mark.parametrize('file,key,value',[
    ('profile.json','schema','af-relay-export-profile/2'),('profile.json','product','lord-z'),
    ('profile.json','lineage_id','relay-v2'),('profile.json','material_delivery','UNKNOWN'),
    ('report.json','geometry_round_trip_clean',False),('report.json','source_sha256','0'*64),
    ('rig-report.json','saved_reload_verified',False),('rig-report.json','original_materials_unchanged',False),
    ('rig-profile.json','schema','af-relay-rig-profile/1'),('rig-receipt.json','status','FAILED'),
    ('receipt.json','acceptance_gate',True),('proof.json','operation_id','foreign'),
    ('rig-proof.json','candidate',{'path':'source.fbx','sha256':'0'*64})])
def test_resealed_contradictions_refuse(packet,file,key,value):
    r,d,docs,seal=packet;docs[file][key]=value;seal()
    with pytest.raises(module().BlinkError):module().validate(d,r)

@pytest.mark.parametrize('file',['source.fbx','rigged.blend','rig-profile.json','rig-report.json','rig-proof.json','rig-receipt.json','profile.json','report.json','proof.json','receipt.json'])
def test_each_stale_file_pin_refuses(packet,file):
    r,d,_,_=packet;(r/file).write_bytes((r/file).read_bytes()+b' ')
    with pytest.raises(module().BlinkError):module().validate(d,r)

@pytest.mark.parametrize('damage',['extra','missing','renderer','output','traversal','descriptor','contract','weights','manual'])
def test_unsupported_declaration_or_frame_chain_refuses(packet,damage):
    r,d,docs,seal=packet;x=d['unity']['relay_blink_frames']
    if damage=='extra':x['allow_unknown']=True
    elif damage=='missing':del x['export_receipt']
    elif damage=='renderer':x['renderer']='Other'
    elif damage=='output':x['output_mesh_asset']='Assets/other.asset'
    elif damage=='traversal':x['output_mesh_asset']='Assets/AvatarFactory/Derived/RelayBlink/relay/../other.asset'
    elif damage=='descriptor':d['descriptor']['eye_look']['blink_blend_shape']='AF_Blink_050'
    elif damage=='manual':d['relay_blink_binding']={'digest':'fake'}
    else:
        docs['report.json']['blink_frame_contract']=copy.deepcopy(docs['report.json']['blink_frame_contract'])
        docs['report.json']['blink_frame_contract']['frames'][0]['weight' if damage=='weights' else 'coordinate_sha256']=26 if damage=='weights' else '0'*64
        seal()
    with pytest.raises(module().BlinkError):module().validate(d,r)

def test_resolved_transport_never_reuses_caller_supplied_binding(packet):
    r,d,_,_=packet
    b=module().validate(d,r)
    p=bridge._write_resolved(r/'evidence','blink',d,relay_blink_binding=b)
    got=json.loads(Path(p).read_text('utf-8'))
    assert got['relay_blink_binding']==b
    d['relay_blink_binding']={'digest':'invented'}
    with pytest.raises((ValueError,module().BlinkError)):
        bridge._write_resolved(r/'evidence','bad',d)

def test_relative_pin_normalizes_to_same_binding(packet):
    r,d,_,_=packet;b=module().validate(d,r)
    d['unity']['relay_blink_frames']['export_receipt']['path']='receipt.json'
    assert module().validate(d,r)==b


def test_bridge_transports_derived_binding_even_with_existing_manifest(packet,monkeypatch):
    from types import SimpleNamespace
    r,d,_,_=packet
    original=r/'manifests/relay.json';write(original,d);d['_path']=str(original)
    monkeypatch.setattr(bridge,'find_editor',lambda *a,**kw:{'version':'test','path':'not-launched.exe'})
    monkeypatch.setattr(bridge,'sync_bridge',lambda *a,**kw:{'files':[]})
    observed=[]
    def run(argv,**kwargs):
        path=Path(argv[argv.index('-afManifest')+1])
        observed.append(json.loads(path.read_text('utf-8')))
        assert path!=original
        Path(argv[argv.index('-afOut')+1]).write_text('{"result":"PASS"}')
        return SimpleNamespace(argv=tuple(argv),returncode=0,stdout='',stderr='')
    result=bridge.run(r,d,runner=run)
    assert result['result']=='PASS'
    assert observed[0]['relay_blink_binding']==module().validate(d,r)
    assert 'relay_blink_binding' not in json.loads(original.read_text('utf-8'))


def test_bridge_refuses_stale_binding_before_sync_or_launch(packet,monkeypatch):
    r,d,_,_=packet;(r/'source.fbx').write_bytes(b'stale')
    def forbidden(*a,**kw):raise AssertionError('mutation/launch reached')
    monkeypatch.setattr(bridge,'find_editor',forbidden)
    monkeypatch.setattr(bridge,'sync_bridge',forbidden)
    with pytest.raises(bridge.BridgeError):bridge.run(r,d,runner=forbidden)


@pytest.mark.parametrize('value',[['Blink',None],['Blink',{}],['Blink']*4])
def test_invalid_shape_inventory_is_refused(packet,value):
    r,d,docs,seal=packet;docs['profile.json']['meshes']['Relay_Body']=value;seal()
    with pytest.raises(module().BlinkError):module().validate(d,r)
