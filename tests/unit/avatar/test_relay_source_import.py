"""Host-side negative controls; these do not launch or simulate a Blender pass."""
import hashlib
import importlib
import json
from pathlib import Path
import struct

import numpy as np
import pytest


def stage():
    return importlib.import_module('blender_scripts.authoring.relay_source_import')


def glb(tmp_path, edit=None):
    p = np.array([[0,0,0],[1,0,0],[0,1,0],[9,9,9]], '<f4')
    n = np.tile(np.array([0,0,1], '<f4'), (4,1))
    uv = np.array([[0,.1],[1,.2],[0,.7],[0,0]], '<f4')
    faces = np.array([0,1,2], '<u4')
    binary = bytearray(); views=[]; acc=[]
    for a, kind, component in [(p,'VEC3',5126),(n,'VEC3',5126),(uv,'VEC2',5126),(faces,'SCALAR',5125)]:
        views.append({'buffer':0,'byteOffset':len(binary),'byteLength':a.nbytes}); binary.extend(a.tobytes())
        acc.append({'bufferView':len(views)-1,'componentType':component,'count':len(a),'type':kind})
    images=[]
    for i in range(3):
        payload=b'synthetic-image-'+bytes([i])
        views.append({'buffer':0,'byteOffset':len(binary),'byteLength':len(payload)}); binary.extend(payload)
        images.append({'bufferView':len(views)-1,'mimeType':'image/jpeg'})
    d={'asset':{'version':'2.0'},'buffers':[{'byteLength':len(binary)}],'bufferViews':views,'accessors':acc,
       'scene':0,'scenes':[{'nodes':[0]}],'nodes':[{'mesh':0}],
       'meshes':[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1,'TEXCOORD_0':2},'indices':3,'material':0,'mode':4}]}],
       'materials':[{'pbrMetallicRoughness':{'baseColorTexture':{'index':0},'metallicRoughnessTexture':{'index':1}},
                     'normalTexture':{'index':2},'doubleSided':True}],
       'textures':[{'source':i} for i in range(3)],'images':images}
    if edit: edit(d)
    js=json.dumps(d).encode(); js+=b' '*((-len(js))%4); binary+=b'\x00'*((-len(binary))%4)
    data=struct.pack('<4sII',b'glTF',2,12+8+len(js)+8+len(binary))+struct.pack('<I4s',len(js),b'JSON')+js+struct.pack('<I4s',len(binary),b'BIN\x00')+binary
    path=tmp_path/'source.glb'; path.write_bytes(data)
    return path,hashlib.sha256(data).hexdigest()


def snapshot(source):
    m=stage(); ids=source['used_vertices']; faces=source['compact_faces']
    normal=m.convert_positions(source['normals'][ids]); normal/=np.linalg.norm(normal,axis=1)[:,None]
    return {'object':'ImportedMesh','mesh':'ImportedMeshData','positions':m.convert_positions(source['positions'][ids]),
            'faces':faces.copy(),'loop_uv':m.convert_uv(source['uv'][source['indices'].ravel()]),
            'loop_normals':normal[faces.ravel()], 'matrix_world':np.eye(4),
            'material_indices':np.zeros(len(faces),dtype=int),'material_count':1,'uv_layer_count':1,
            'modifiers':[],'vertex_groups':0,'shape_keys':0,'animation':False,
            'image_hashes':list(source['image_hashes']),
            'material_roles':source['material_roles'].copy(), 'material':{},
            'normal_strength':1.,'backface_culling':False,
            'uv_layer_name':'UVMap','uv_active_name':'UVMap','uv_render_name':'UVMap','normal_uv_map':'UVMap',
            'material_routes':{'base_color':'TEX_IMAGE.Color','metallic':'SEPARATE_COLOR.Blue',
                               'roughness':'SEPARATE_COLOR.Green','normal':'NORMAL_MAP.TANGENT'},
            'image_colorspaces':{source['material_roles']['base_color']:'sRGB',
               source['material_roles']['metallic_roughness']:'Non-Color',source['material_roles']['normal']:'Non-Color'}}


def test_exact_source_uses_documented_frame_uv_conversion_and_used_vertex_map(tmp_path):
    m=stage(); path,sha=glb(tmp_path); source=m.load_source(path,sha)
    assert source['source_sha256']==sha
    assert source['used_vertices'].tolist()==[0,1,2]
    assert source['stored_vertices']==4
    np.testing.assert_array_equal(m.convert_positions(np.array([[1,2,3]],dtype=np.float32)),[[1,-3,2]])
    measurement=m.verify_import(source,snapshot(source),face_samples=2)
    assert measurement['status']=='IMPORT_PRESERVATION_MEASURED'
    assert measurement['candidate_vertex_count']==3
    assert len(measurement['samples']['candidate_to_source_mm'])==5
    assert measurement['samples']['candidate_to_source_mm']==[0.]*5


def test_wrong_source_hash_refuses(tmp_path):
    m=stage(); path,_=glb(tmp_path)
    with pytest.raises(m.ImportRefused,match='hash'): m.load_source(path,'0'*64)


@pytest.mark.parametrize('mutation', ['uri','skin','animation','morph','extension','nodes','matrix','attribute','primitive','material'])
def test_unsupported_source_contract_refuses_before_import(tmp_path,mutation):
    def edit(d):
        p=d['meshes'][0]['primitives'][0]
        if mutation=='uri': d['images'][0]={'uri':'unbound-file.jpg'}
        if mutation=='skin': d['skins']=[{}]
        if mutation=='animation': d['animations']=[{}]
        if mutation=='morph': p['targets']=[{'POSITION':0}]
        if mutation=='extension': d['extensionsUsed']=['UNKNOWN']
        if mutation=='nodes': d['nodes'].append({'mesh':0})
        if mutation=='matrix': d['nodes'][0]['translation']=[1,0,0]
        if mutation=='attribute': p['attributes']['COLOR_0']=0
        if mutation=='primitive': p['mode']=5
        if mutation=='material': d['materials'][0]['pbrMetallicRoughness']['baseColorFactor']=[.5,1,1,1]
    path,sha=glb(tmp_path,edit); m=stage()
    with pytest.raises(m.ImportRefused): m.load_source(path,sha)


@pytest.mark.parametrize('mutation',['position','face','uv','normal','image','role','world','modifier','groups','shape','material_index','colorspace','channel','normal_uv','active_uv'])
def test_imported_changes_refuse_instead_of_claiming_preservation(tmp_path,mutation):
    m=stage(); path,sha=glb(tmp_path); source=m.load_source(path,sha); snap=snapshot(source)
    if mutation=='position': snap['positions'][0,0]+=.0001
    if mutation=='face': snap['faces']=snap['faces'][:,[0,2,1]]
    if mutation=='uv': snap['loop_uv'][0,0]+=.001
    if mutation=='normal': snap['loop_normals'][0]*=-1
    if mutation=='image': snap['image_hashes'][0]='0'*64
    if mutation=='role': snap['material_roles']['normal']=source['material_roles']['base_color']
    if mutation=='world': snap['matrix_world'][0,3]=1
    if mutation=='modifier': snap['modifiers']=['SUBSURF']
    if mutation=='groups': snap['vertex_groups']=1
    if mutation=='shape': snap['shape_keys']=1
    if mutation=='material_index': snap['material_indices'][0]=1
    if mutation=='colorspace': snap['image_colorspaces'][source['material_roles']['normal']]='sRGB'
    if mutation=='channel': snap['material_routes']['roughness']='SEPARATE_COLOR.Blue'
    if mutation=='normal_uv': snap['normal_uv_map']='MissingUV'
    if mutation=='active_uv': snap['uv_active_name']='MissingUV'
    with pytest.raises(m.ImportRefused): m.verify_import(source,snap,face_samples=2)


def test_runtime_refuses_without_transaction_before_bpy_access(monkeypatch):
    m=stage(); monkeypatch.delenv('AF_BLENDER_TRANSACTION',raising=False)
    from factory.supervisor.lease import LeaseError
    with pytest.raises(LeaseError): m.run({},repo_root=Path('.'))


def test_fresh_output_paths_never_overwrite_and_never_escape_staging(tmp_path):
    m=stage(); root=tmp_path/'stage'; job={'staging':str(root),'receipt':str(root/'receipt.json')}
    paths=m.output_paths(job)
    assert paths['candidate']==root/'source-scene.blend'
    root.mkdir(); paths['candidate'].write_bytes(b'existing')
    with pytest.raises(m.ImportRefused,match='exists'): m.output_paths(job)
    job['receipt']=str(tmp_path/'outside.json')
    with pytest.raises(m.ImportRefused): m.output_paths(job)


def test_geometry_consumption_receipt_passes_existing_gate_and_hash_tamper_fails(tmp_path):
    m=stage(); path,sha=glb(tmp_path); source=m.load_source(path,sha)
    measure=m.verify_import(source,snapshot(source),face_samples=2)
    out=tmp_path/'stage'; out.mkdir(); candidate=out/'source-scene.blend'; candidate.write_bytes(b'synthetic-blend-not-Blender-proof')
    job={'operation_id':'unit-op','action':'source-import','derivation':'EXACT_SOURCE_EXTRACTION',
         'construction_source':{'path':str(path),'sha256':sha,'objects':[m.SOURCE_OBJECT],'appearance_sources':[]},
         'acceptance':{'correspondence':{'meaning':'Exact frame-mapped correspondence in mm',
          'candidate_to_source':{'p99_mm':.001,'max_mm':.001},'source_to_candidate':{'p99_mm':.001,'max_mm':.001},
          'min_face_interior_samples':2}}}
    receipt=m.write_evidence(job,source,measure,candidate,out/'receipt.json')
    from factory.qa.sourcegate import postflight
    assert postflight(job,receipt,out)==[]
    candidate.write_bytes(b'replaced')
    assert postflight(job,receipt,out)
