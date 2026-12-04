"""Source-bound diagnostic import, launched only through tools.lb_qa.

Supports the measured Relay source container: one identity node, mesh and
triangle primitive, POSITION/NORMAL/TEXCOORD_0, core unit-factor PBR with three
embedded textures. Unsupported input refuses; nothing is remodeled or guessed.
No rig, landmarks, anatomy, performance or visual acceptance is authored here.

The pinned glTF importer maps XYZ to X,-Z,Y and UV to U,1-V. It compacts only
unused accessor rows; merge_vertices=False preserves every used render vertex.
We verify this explicit map, exact triangle order and loop UVs before save and
again after reopening the fresh blend. Texture bytes/role bindings are checked;
renderer equivalence remains a live-inspection question, not a byte-hash claim.

Command (after PROJECT registration and stamped plan/writer job exist):
    python -m tools.lb_qa relay_source_import -- --job <stamped-job.json>
No source .blend is required. The GLB is read only from construction_source.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.supervisor.lease import assert_inherited_transaction
from factory.dcc import gltf, gltfcheck

SOURCE_OBJECT = 'node-0.mesh-0.primitive-0'
STAGE = 'relay_source_import'
FRAME = [[1,0,0,0],[0,0,-1,0],[0,1,0,0],[0,0,0,1]]
NORMAL_VECTOR_TOLERANCE = 2e-4  # Comparison bound; actual Blender execution remains required.


class ImportRefused(RuntimeError):
    pass


def need(condition, message):
    if not condition:
        raise ImportRefused(message)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1<<20), b''):
            h.update(block)
    return h.hexdigest()


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def convert_positions(a):
    result=np.asarray(a,dtype=np.float32)[:,[0,2,1]].copy()
    result[:,1]*=-1
    return result


def convert_uv(a):
    # Same two float32 operations as pinned importer, including rounding.
    result=np.asarray(a,dtype=np.float32).copy()
    result[:,1]*=-1; result[:,1]+=1
    return result


def _extensions(value):
    if isinstance(value,dict):
        return bool(value.get('extensions')) or any(_extensions(v) for v in value.values())
    return isinstance(value,list) and any(_extensions(v) for v in value)


def load_source(path, expected_sha256):
    """Pure read-only source validation; never loads external buffer/image URIs."""
    path=Path(path)
    need(path.suffix.lower()=='.glb','source must be one GLB')
    actual=sha(path); need(actual==expected_sha256,'source hash mismatch')
    d,binary=gltf._read_container(path)
    need(binary is not None and len(d.get('buffers',[]))==1 and 'uri' not in d['buffers'][0],
         'one embedded buffer required; external data refused')
    need(not d.get('skins') and not d.get('animations') and not d.get('cameras'),'rig/animation/cameras unsupported')
    need(not d.get('extensionsUsed') and not d.get('extensionsRequired') and not _extensions(d),'extensions unsupported')
    need(len(d.get('nodes',[]))==len(d.get('meshes',[]))==len(d.get('scenes',[]))==1,'one node/mesh/scene required')
    node=d['nodes'][0]
    need(node.get('mesh')==0 and not node.get('children') and node.get('skin') is None,'source node ownership unsupported')
    need(d.get('scene',0)==0 and d['scenes'][0].get('nodes')==[0],'scene ownership unsupported')
    need(node.get('translation',[0,0,0])==[0,0,0] and node.get('rotation',[0,0,0,1])==[0,0,0,1]
         and node.get('scale',[1,1,1])==[1,1,1]
         and node.get('matrix',np.eye(4).ravel().tolist())==np.eye(4).ravel().tolist(),'identity node transform required')
    primitives=d['meshes'][0].get('primitives',[])
    need(len(primitives)==1,'one primitive required')
    prim=primitives[0]
    need(prim.get('mode',4)==4 and not prim.get('targets') and not d['meshes'][0].get('weights'),'triangle-only static primitive required')
    need(set(prim.get('attributes',{}))=={'POSITION','NORMAL','TEXCOORD_0'},'unsupported attribute inventory')
    need(prim.get('material')==0 and len(d.get('materials',[]))==1,'one material required')
    arrays={}
    for role,width in [('POSITION',3),('NORMAL',3),('TEXCOORD_0',2)]:
        ai=prim['attributes'][role]
        need(d['accessors'][ai].get('componentType')==5126,'float32 source attributes required')
        a=gltfcheck.read_accessor(d,[binary],ai,role)
        need(a.ndim==2 and a.shape[1]==width and len(a)>0 and np.isfinite(a).all(),'invalid '+role)
        arrays[role]=a.astype(np.float32)
    n=len(arrays['POSITION'])
    need(len(arrays['NORMAL'])==len(arrays['TEXCOORD_0'])==n,'attribute count mismatch')
    need(np.all(np.linalg.norm(arrays['NORMAL'].astype(float),axis=1)>0),'zero source normal')
    indices=gltfcheck.read_accessor(d,[binary],prim.get('indices'),'indices').ravel()
    need(len(indices)>0 and len(indices)%3==0 and np.isfinite(indices).all() and np.all(indices==np.floor(indices))
         and np.all(indices>=0) and np.all(indices<n),'invalid triangle indices')
    indices=indices.astype(np.int64).reshape(-1,3)
    used, inverse=np.unique(indices,return_inverse=True)
    material=d['materials'][0]; pbr=material.get('pbrMetallicRoughness',{})
    need(pbr.get('baseColorFactor',[1]*4)==[1]*4 and pbr.get('metallicFactor',1)==1 and pbr.get('roughnessFactor',1)==1,
         'non-unit PBR factors unsupported')
    need(material.get('alphaMode','OPAQUE')=='OPAQUE' and material.get('doubleSided',False) is True
         and material.get('emissiveFactor',[0,0,0])==[0,0,0] and not material.get('emissiveTexture')
         and not material.get('occlusionTexture'),'material mode unsupported')
    roles={'base_color':pbr.get('baseColorTexture'),'metallic_roughness':pbr.get('metallicRoughnessTexture'),
           'normal':material.get('normalTexture')}
    need(len(d.get('images',[]))==len(d.get('textures',[]))==3,'three embedded source images/textures required')
    image_hashes=[]
    for image in d['images']:
        need('uri' not in image and 'bufferView' in image and image.get('mimeType') in ('image/png','image/jpeg'),
             'embedded PNG/JPEG required; image URI refused')
        payload,stride=gltf._view_bytes(d,[binary],image['bufferView'])
        need(not stride,'strided image bytes unsupported')
        image_hashes.append(hashlib.sha256(payload).hexdigest())
    need(len(set(image_hashes))==3,'ambiguous shared image roles unsupported')
    role_hashes={}
    for role,ref in roles.items():
        need(isinstance(ref,dict) and ref.get('texCoord',0)==0 and ref.get('scale',1)==1,'unsupported texture role/UV/strength')
        ti=ref.get('index'); need(type(ti) is int and 0<=ti<3,'invalid texture role index')
        tex=d['textures'][ti]; image=tex.get('source')
        need(type(image) is int and 0<=image<3,'invalid image binding')
        if 'sampler' in tex:
            sampler=d['samplers'][tex['sampler']]
            need(sampler.get('wrapS',10497)==sampler.get('wrapT',10497)==10497
                 and sampler.get('magFilter',9729)==9729 and sampler.get('minFilter',9987) in (9729,9987),
                 'only repeat/linear texture sampling supported')
        role_hashes[role]=image_hashes[image]
    need(len(set(role_hashes.values()))==3,'each source image must serve its declared role')
    need(sha(path)==actual,'source changed while reading')
    return dict(path=str(path.resolve()),source_sha256=actual,document=d,positions=arrays['POSITION'],
                normals=arrays['NORMAL'],uv=arrays['TEXCOORD_0'],indices=indices,used_vertices=used,
                compact_faces=inverse.reshape(-1,3),stored_vertices=n,image_hashes=image_hashes,material_roles=role_hashes)


def verify_import(source, snapshot, *, face_samples):
    """Compare measured Blender arrays with the exact importer correspondence."""
    need(type(face_samples) is int and 1<=face_samples<=1000000,'bounded positive face sample count required')
    ids=source['used_vertices']; indices=source['indices']; faces=source['compact_faces']
    expected=convert_positions(source['positions'][ids]); got=np.asarray(snapshot['positions'])
    need(np.array_equal(got,expected),'imported positions differ from exact axis-converted source')
    need(np.array_equal(snapshot['faces'],faces),'imported triangle indices/order differ')
    expected_uv=convert_uv(source['uv'][indices.ravel()])
    need(np.array_equal(snapshot['loop_uv'],expected_uv),'imported loop UV differs from documented float32 V flip')
    need(np.array_equal(snapshot['matrix_world'],np.eye(4)),'unexpected world transform')
    need(snapshot['uv_layer_count']==1 and snapshot['material_count']==1
         and np.array_equal(snapshot['material_indices'],np.zeros(len(faces),dtype=int)),'UV/material slot assignment changed')
    need(all(snapshot[k]=='UVMap' for k in ('uv_layer_name','uv_active_name','uv_render_name','normal_uv_map')),
         'active/render/normal-map UV binding changed')
    need(not snapshot['modifiers'] and not snapshot['vertex_groups'] and not snapshot['shape_keys']
         and not snapshot['animation'],'unexpected rig, shape or modifier')
    normals=convert_positions(source['normals'][ids]).astype(float)
    normals/=np.linalg.norm(normals,axis=1)[:,None]
    observed=np.asarray(snapshot['loop_normals'],dtype=float)
    need(observed.shape==(indices.size,3) and np.isfinite(observed).all(),'invalid imported corner normals')
    normal_error=np.linalg.norm(observed-normals[faces.ravel()],axis=1)
    need(float(normal_error.max())<=NORMAL_VECTOR_TOLERANCE,
         'imported normal direction changed: '+json.dumps({
             'max_vector_error':float(normal_error.max()),
             'p99_vector_error':float(np.percentile(normal_error,99)),
             'failed_corners':int(np.count_nonzero(normal_error>NORMAL_VECTOR_TOLERANCE)),
             'flat_faces':snapshot.get('flat_faces'),
             'has_custom_normals':snapshot.get('has_custom_normals'),
             'worst_observed':observed[int(normal_error.argmax())].tolist(),
             'worst_source':normals[faces.ravel()[int(normal_error.argmax())]].tolist()}))
    need(Counter(snapshot['image_hashes'])==Counter(source['image_hashes']),'packed image bytes changed/missing')
    need(snapshot['material_roles']==source['material_roles'],'material texture-role binding changed')
    need(snapshot['material_routes']=={'base_color':'TEX_IMAGE.Color','metallic':'SEPARATE_COLOR.Blue',
         'roughness':'SEPARATE_COLOR.Green','normal':'NORMAL_MAP.TANGENT'},'material channel/normal-space routing changed')
    colors=snapshot['image_colorspaces']; role=source['material_roles']
    need(colors[role['base_color']]=='sRGB' and colors[role['metallic_roughness']]=='Non-Color'
         and colors[role['normal']]=='Non-Color','image colorspace changed')
    need(snapshot['normal_strength']==1. and snapshot['backface_culling'] is False,'material strength/culling changed')
    sample_ids=np.linspace(0,len(faces)-1,face_samples,dtype=np.int64)
    vertex_mm=np.linalg.norm(got.astype(float)-expected.astype(float),axis=1)*1000
    center_mm=np.linalg.norm(got[faces[sample_ids]].astype(float).mean(axis=1)
                            -expected[faces[sample_ids]].astype(float).mean(axis=1),axis=1)*1000
    values=np.concatenate((vertex_mm,center_mm)).tolist()
    return dict(status='IMPORT_PRESERVATION_MEASURED',candidate_object=snapshot['object'],
                candidate_vertex_count=len(ids),source_vertex_count=len(ids),source_face_ids=list(range(len(faces))),
                sampling={'candidate_vertices':len(ids),'source_vertices':len(ids),
                          'candidate_face_interior':face_samples,'source_face_interior':face_samples},
                samples={'candidate_to_source_mm':values,'source_to_candidate_mm':values.copy()},
                mapping={'source_node':0,'source_mesh':0,'source_primitive':0,'source_object':SOURCE_OBJECT,
                         'blender_object':snapshot['object'],'blender_mesh':snapshot['mesh'],
                         'stored_accessor_vertices':source['stored_vertices'],'used_source_vertices':len(ids),
                         'unused_accessor_rows_not_imported':source['stored_vertices']-len(ids),
                         'blender_vertex_to_source_accessor_rule':'sorted unique original triangle indices',
                         'vertex_map_sha256':array_hash(ids.astype('<i8')),
                         'source_triangle_indices_sha256':array_hash(indices.astype('<i8')),
                         'source_scene_to_blender':FRAME,'scale':1.0,'uv_conversion':'float32: v *= -1; v += 1',
                         'face_sample_ids':sample_ids.tolist(),'face_samples_with_replacement':face_samples>len(faces)},
                preservation={'position_exact':True,'triangle_indices_exact':True,'loop_uv_exact_after_conversion':True,
                              'packed_images_sha256':source['image_hashes'],'material_role_images':role,
                              'normal_vector_max_error':float(normal_error.max()),
                              'normal_vector_tolerance':NORMAL_VECTOR_TOLERANCE},
                bounds_blender={'min':got.min(axis=0).tolist(),'max':got.max(axis=0).tolist()},
                material_snapshot=snapshot['material'],acceptance_gate=False,
                limitations=['Diagnostic import only; no mechanics, anatomy or triangle-budget acceptance',
                             'Image-byte and role preservation is not rendered appearance parity',
                             'No landmark, side, fit, rig or runtime feature inferred'])


def output_paths(job):
    need(job.get('staging') and job.get('receipt'),'staging and receipt required')
    root=Path(job['staging']).resolve(); receipt=Path(job['receipt']).resolve()
    try: receipt.relative_to(root)
    except ValueError: raise ImportRefused('receipt outside staging')
    paths={'candidate':root/'source-scene.blend','measurement':root/'source-import.json',
           'proof':root/'source-consumption.json','receipt':receipt}
    need(len(set(paths.values()))==4,'artifact paths collide')
    need(all(not p.exists() for p in paths.values()),'output artifact already exists')
    return paths


def _write(path, value):
    with Path(path).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,indent=2,allow_nan=False); f.write('\n')


def write_evidence(job, source, measurement, candidate, receipt_path):
    """Write existing consumption schema; testable independently of Blender."""
    need(sha(source['path'])==source['source_sha256'],'source postflight hash mismatch')
    candidate=Path(candidate); root=candidate.parent
    binding={'path':candidate.name,'sha256':sha(candidate)}
    proof={'schema':'af-source-consumption-proof/1','operation_id':job['operation_id'],'action':job['action'],
           'candidate':binding,'construction_source':job['construction_source'],'appearance_sources':[],
           'per_object':{SOURCE_OBJECT:measurement},'diagnostics':{'source_postflight_sha256':sha(source['path'])}}
    proof_path=root/'source-consumption.json'; _write(proof_path,proof)
    values=np.asarray(measurement['samples']['candidate_to_source_mm'])
    stats={'p50_mm':float(np.percentile(values,50)),'p99_mm':float(np.percentile(values,99)),
           'max_mm':float(values.max()),'n':len(values)}
    receipt={'schema':'af-relay-source-import-receipt/1','operation_id':job['operation_id'],'action':job['action'],
             'candidate':binding,'source_consumption':{'proof':{'path':proof_path.name,'sha256':sha(proof_path)},
             'summary':{SOURCE_OBJECT:{'candidate_to_source':stats,'source_to_candidate':dict(stats)}}},
             'status':'DIAGNOSTIC_PREPARATION_ONLY','acceptance_gate':False}
    _write(receipt_path,receipt)
    return receipt


def _snapshot(bpy):  # Executed only inside leased Blender, never by host tests.
    objects=list(bpy.data.objects)
    need(len(objects)==1 and objects[0].type=='MESH','import created unexpected objects')
    obj=objects[0]; mesh=obj.data
    need(all(len(p.vertices)==3 for p in mesh.polygons),'non-triangle imported polygon')
    p=np.empty(len(mesh.vertices)*3,dtype=np.float32); mesh.vertices.foreach_get('co',p)
    faces=np.empty(len(mesh.loops),dtype=np.int64); mesh.loops.foreach_get('vertex_index',faces)
    need(len(mesh.uv_layers)==1,'expected one UV layer')
    uv=np.empty(len(mesh.loops)*2,dtype=np.float32); mesh.uv_layers[0].data.foreach_get('uv',uv)
    normals=np.empty(len(mesh.corner_normals)*3,dtype=np.float32); mesh.corner_normals.foreach_get('vector',normals)
    mi=np.empty(len(mesh.polygons),dtype=np.int32); mesh.polygons.foreach_get('material_index',mi)
    image_hashes=[]; colors={}; image_by_name={}; image_inventory=[]
    for image in bpy.data.images:
        need(image.packed_file is not None,'unpacked or unbound image found')
        digest=hashlib.sha256(bytes(image.packed_file.data)).hexdigest()
        image_hashes.append(digest); colors[digest]=image.colorspace_settings.name; image_by_name[image.name]=digest
        image_inventory.append({'name':image.name,'sha256':digest,'dimensions':list(image.size),
                                'colorspace':image.colorspace_settings.name})
    need(len(mesh.materials)==1 and mesh.materials[0] is not None,'expected one material')
    mat=mesh.materials[0]; need(mat.use_nodes and mat.node_tree,'material nodes missing')
    nodes=mat.node_tree.nodes
    shaders=[n for n in nodes if n.type=='BSDF_PRINCIPLED']
    outputs=[n for n in nodes if n.type=='OUTPUT_MATERIAL' and n.is_active_output]
    need(len(shaders)==len(outputs)==1,'unsupported shader graph')
    shader=shaders[0]
    need(len(outputs[0].inputs['Surface'].links)==1 and outputs[0].inputs['Surface'].links[0].from_node==shader,
         'material surface is not imported Principled shader')
    def image_sources(socket,visited=None):
        visited=set() if visited is None else visited
        found=set()
        for link in socket.links:
            node=link.from_node
            need(node.name not in visited,'shader graph cycle')
            if node.type=='TEX_IMAGE':
                need(node.image is not None,'missing texture image')
                found.add(image_by_name[node.image.name])
            else:
                for inp in node.inputs: found.update(image_sources(inp,visited|{node.name}))
        return found
    roles={}
    for role,sockets in [('base_color',['Base Color']),('metallic_roughness',['Metallic','Roughness']),('normal',['Normal'])]:
        per_socket=[image_sources(shader.inputs[k]) for k in sockets]
        need(all(len(x)==1 for x in per_socket) and all(x==per_socket[0] for x in per_socket),'ambiguous texture role graph')
        roles[role]=next(iter(per_socket[0]))
    normal_nodes=[n for n in nodes if n.type=='NORMAL_MAP']
    need(len(normal_nodes)==1,'one source normal-map node required')
    def from_socket(socket):
        need(len(socket.links)==1,'missing or ambiguous material link')
        link=socket.links[0]
        return link.from_node,link.from_socket.name
    base,base_channel=from_socket(shader.inputs['Base Color'])
    metallic,metal_channel=from_socket(shader.inputs['Metallic'])
    roughness,rough_channel=from_socket(shader.inputs['Roughness'])
    normal,normal_channel=from_socket(shader.inputs['Normal'])
    need(metallic==roughness and metallic.type=='SEPARATE_COLOR' and metallic.mode=='RGB',
         'metal/rough channel split changed')
    mr_image,mr_channel=from_socket(metallic.inputs[0])
    n_image,n_channel=from_socket(normal_nodes[0].inputs['Color'])
    need(mr_image.type==n_image.type=='TEX_IMAGE' and mr_channel==n_channel=='Color'
         and normal==normal_nodes[0] and normal_channel=='Normal','texture source route changed')
    for texture in (base,mr_image,n_image):
        need(texture.type=='TEX_IMAGE' and texture.extension=='REPEAT' and texture.interpolation=='Linear'
             and not texture.inputs['Vector'].links,'unexpected texture transform or sampling')
    need(not shader.inputs['Alpha'].links and shader.inputs['Alpha'].default_value==1.,'opaque alpha changed')
    routes={'base_color':base.type+'.'+base_channel,'metallic':metallic.type+'.'+metal_channel,
            'roughness':roughness.type+'.'+rough_channel,'normal':normal.type+'.'+normal.space}
    graph={'name':mat.name,'images':image_inventory,
           'nodes':[{'name':n.name,'type':n.type,'image':getattr(getattr(n,'image',None),'name',None)} for n in nodes],
           'links':[{'from':[l.from_node.name,l.from_socket.name],'to':[l.to_node.name,l.to_socket.name]} for l in mat.node_tree.links]}
    return dict(object=obj.name,mesh=mesh.name,positions=p.reshape(-1,3),faces=faces.reshape(-1,3),
                loop_uv=uv.reshape(-1,2),loop_normals=normals.reshape(-1,3),matrix_world=np.asarray(obj.matrix_world),
                material_indices=mi,material_count=len(mesh.materials),uv_layer_count=len(mesh.uv_layers),
                uv_layer_name=mesh.uv_layers[0].name,
                uv_active_name=mesh.uv_layers.active.name if mesh.uv_layers.active else None,
                uv_render_name=next((layer.name for layer in mesh.uv_layers if layer.active_render),None),
                normal_uv_map=normal_nodes[0].uv_map,
                modifiers=[m.type for m in obj.modifiers],vertex_groups=len(obj.vertex_groups),
                shape_keys=len(mesh.shape_keys.key_blocks) if mesh.shape_keys else 0,
                animation=bool(obj.animation_data or mesh.animation_data or mat.animation_data),
                has_custom_normals=mesh.has_custom_normals,flat_faces=sum(not p.use_smooth for p in mesh.polygons),
                image_hashes=image_hashes,image_colorspaces=colors,material_roles=roles,material_routes=routes,material=graph,
                normal_strength=float(normal_nodes[0].inputs['Strength'].default_value),backface_culling=mat.use_backface_culling)


def run(job, *, repo_root=REPO):
    assert_inherited_transaction(STAGE)  # Before importing bpy or touching the scene.
    from tools.lb_qa import require_product_authority
    product=job.get('avatar_id') or job.get('product')
    authority=require_product_authority(STAGE,(),repo_root=repo_root,product=product,job=job)
    need(authority is not None,'registered product and live writer required')
    need(job.get('derivation')=='EXACT_SOURCE_EXTRACTION','source import requires EXACT_SOURCE_EXTRACTION')
    bound=job.get('construction_source') or {}
    need(bound.get('objects')==[SOURCE_OBJECT] and not bound.get('appearance_sources'),
         'exact primitive ownership and embedded appearance required')
    need(job.get('operation_id') and job.get('action') and job.get('lineage_id'),'operation/action/lineage required')
    source_path=Path(bound['path']); source_path=source_path if source_path.is_absolute() else Path(repo_root)/source_path
    source=load_source(source_path,bound['sha256'])
    paths=output_paths(job); need(source_path.resolve() not in paths.values(),'source/output collision')
    samples=job['acceptance']['correspondence']['min_face_interior_samples']
    need(type(samples) is int and 1<=samples<=1000000,'bounded positive sample count required')
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system='METRIC'; bpy.context.scene.unit_settings.scale_length=1.0
    need(bpy.app.debug_value!=100,'debug mode disables required axis conversion')
    bpy.ops.import_scene.gltf(filepath=str(source_path),merge_vertices=False,import_shading='NORMALS',
                              import_pack_images=True,import_unused_materials=True,import_merge_material_slots=False)
    # The Blender 4.5 setter encodes short2 normals with an azimuth dead zone.
    # Keep the source directions in its supported full-precision corner layer.
    # Verify the importer correspondence before binding that shading layer.
    before=_snapshot(bpy)
    need(np.array_equal(before['faces'],source['compact_faces']),'cannot bind source normals to changed faces')
    need(np.array_equal(before['positions'],convert_positions(source['positions'][source['used_vertices']])),
         'cannot bind source normals to changed positions')
    source_normals=convert_positions(source['normals']).astype(np.float64)
    source_normals/=np.linalg.norm(source_normals,axis=1)[:,None]
    mesh=bpy.data.objects[before['object']].data
    old_normal=mesh.attributes.get('custom_normal')
    need(old_normal is not None,'importer supplied no custom-normal layer')
    mesh.attributes.remove(old_normal)
    exact_normal=mesh.attributes.new(name='custom_normal',type='FLOAT_VECTOR',domain='CORNER')
    need(exact_normal.name=='custom_normal' and exact_normal.data_type=='FLOAT_VECTOR'
         and exact_normal.domain=='CORNER' and len(exact_normal.data)==len(mesh.loops),
         'full-precision source-normal storage unavailable')
    exact_normal.data.foreach_set('vector',source_normals[source['indices'].ravel()].astype(np.float32).ravel())
    mesh.update()
    measure=verify_import(source,_snapshot(bpy),face_samples=samples)
    need(sha(source_path)==source['source_sha256'],'source changed during import')
    paths['candidate'].parent.mkdir(parents=True,exist_ok=True)
    need(not paths['candidate'].exists(),'candidate already exists')
    bpy.ops.wm.save_as_mainfile(filepath=str(paths['candidate']),check_existing=False)
    _sr_stage_report.write_stage_report(_SRPath(str(paths['candidate'])), stage='relay_source_import')
    bpy.ops.wm.open_mainfile(filepath=str(paths['candidate']),load_ui=False)
    reloaded=verify_import(source,_snapshot(bpy),face_samples=samples)
    need(reloaded==measure,'saved/reopened import measurements differ')
    report={'schema':'af-relay-source-import/1','product':product,'lineage_id':job['lineage_id'],
            'source_path':str(source_path),'source_sha256':source['source_sha256'],
            'source_postflight_sha256':sha(source_path),'source_document':source['document'],
            'blender_version':bpy.app.version_string,'saved_reload_verified':True,'measurement':measure,
            'status':'DIAGNOSTIC_PREPARATION_ONLY','acceptance_gate':False}
    _write(paths['measurement'],report)
    receipt=write_evidence(job,source,measure,paths['candidate'],paths['receipt'])
    from factory.qa.sourcegate import postflight
    problems=postflight(job,receipt,paths['candidate'].parent)
    need(not problems,'source postflight refused: '+repr(problems))
    return receipt


def main(argv=None):
    parser=argparse.ArgumentParser(); parser.add_argument('--job',required=True)
    args=parser.parse_args(argv)
    with Path(args.job).open(encoding='utf-8') as f: job=json.load(f)
    run(job)
    return 0


if __name__=='__main__':
    main(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
