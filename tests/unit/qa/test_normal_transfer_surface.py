"""Host refusal/measurement controls. No Blender or avatar transformation."""
import copy
import importlib
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from tests.unit.avatar.test_relay_source_import import glb


def stage():
    spec = importlib.util.find_spec('blender_scripts.qa.normal_transfer_surface')
    assert spec is not None, 'normal-only surface diagnostic is not implemented'
    return importlib.import_module(spec.name)


def parameters():
    selection = dict(node=0, mesh=0, primitive=0, material=0, texcoord=0, blender_uv='UVMap')
    return dict(source_selection={**selection, 'normal_image_sha256': '1'*64},
                target_selection=selection, target_to_source_gltf=np.eye(4).tolist(),
                resolution=64, cage_extrusion=.01, max_ray_distance=.05, margin=0)


def test_point_normals_preserve_split_gltf_vertices_and_compact_loop_order():
    m=stage()
    data={'normals':np.asarray([[0,0,2],[1,0,0],[0,1,0],[0,0,-3]],np.float32),
          'used_vertices':np.asarray([0,2,3]),'indices':np.asarray([[0,2,3],[3,2,0]])}
    result=m.point_normals(data)
    expected=np.asarray([[0,-1,0],[0,0,1],[0,1,0]],np.float32)
    np.testing.assert_array_equal(result,expected)
    np.testing.assert_array_equal(result[[0,1,2,2,1,0]],
        m.importer.convert_positions(data['normals']/np.linalg.norm(data['normals'],axis=1)[:,None])[data['indices'].ravel()])


def job(tmp_path):
    return dict(product='relay', action='normal-diagnostic', lineage_id='relay-v1',
                operation_id='normal-test', derivation='NORMAL_SURFACE_DIAGNOSTIC',
                construction_source=dict(schema='af-normal-surface-sources/1', operation='NORMAL_ONLY_BAKE',
                    source=dict(id='raw', path=str(tmp_path/'raw.glb'), sha256='a'*64,
                                objects=['node-0.mesh-0.primitive-0']),
                    target=dict(id='remesh', path=str(tmp_path/'target.glb'), sha256='b'*64,
                                objects=['node-0.mesh-0.primitive-0'])),
                acceptance=dict(diagnostic_only=True, normal_surface=parameters()),
                staging=str(tmp_path/'fresh'), receipt=str(tmp_path/'fresh'/'receipt.json'))


def test_registration_preserves_axes_and_explicit_uniform_scale():
    m=stage(); p=parameters()
    p['target_to_source_gltf']=[[0,-2,0,1],[2,0,0,2],[0,0,2,3],[0,0,0,1]]
    m.validate_parameters(p)
    np.testing.assert_allclose(m.blender_registration(p), [[0,0,-2,1],[0,2,0,-3],[2,0,0,2],[0,0,0,1]])


@pytest.mark.parametrize('mutation', ['missing_transform','reflection','shear','perspective','nan','unlimited_ray',
                                    'negative_cage','padding','huge_resolution','wrong_uv','unbound_normal','unknown'])
def test_unsupported_or_unbound_parameters_refuse(mutation):
    m=stage(); p=parameters()
    if mutation=='missing_transform': p.pop('target_to_source_gltf')
    if mutation=='reflection': p['target_to_source_gltf'][0][0]=-1
    if mutation=='shear': p['target_to_source_gltf'][0][1]=.1
    if mutation=='perspective': p['target_to_source_gltf'][3][0]=.1
    if mutation=='nan': p['cage_extrusion']=float('nan')
    if mutation=='unlimited_ray': p['max_ray_distance']=0
    if mutation=='negative_cage': p['cage_extrusion']=-.01
    if mutation=='padding': p['margin']=8
    if mutation=='huge_resolution': p['resolution']=8192
    if mutation=='wrong_uv': p['target_selection']['texcoord']=1
    if mutation=='unbound_normal': p['source_selection'].pop('normal_image_sha256')
    if mutation=='unknown': p['fill_misses']=True
    with pytest.raises(m.Refused): m.validate_parameters(p)


def test_job_binds_two_distinct_sources_and_fresh_output(tmp_path):
    m=stage(); j=job(tmp_path)
    assert m.validate_job(j,tmp_path)['normal'].name=='normal.png'
    Path(j['staging']).mkdir()
    with pytest.raises(m.Refused,match='fresh'): m.validate_job(j,tmp_path)


@pytest.mark.parametrize('mutation',['read_only','assembly','one_source','extra_input','same_file','receipt_escape','unbound_settings'])
def test_wrong_authority_shape_refuses_before_model_access(tmp_path,mutation):
    m=stage(); j=job(tmp_path)
    if mutation=='read_only': j['derivation']='READ_ONLY'
    if mutation=='assembly': j['derivation']='DIAGNOSTIC_SCENE_ASSEMBLY'
    if mutation=='one_source': j['construction_source'].pop('source')
    if mutation=='extra_input': j['construction_source']['third']={}
    if mutation=='same_file': j['construction_source']['target']['path']=j['construction_source']['source']['path']
    if mutation=='receipt_escape': j['receipt']=str(tmp_path/'receipt.json')
    if mutation=='unbound_settings': j['acceptance'].pop('normal_surface')
    with pytest.raises(m.Refused): m.validate_job(j,tmp_path)


def test_missing_lease_precedes_every_output_and_bpy_access(tmp_path,monkeypatch):
    m=stage(); monkeypatch.delenv('AF_BLENDER_TRANSACTION',raising=False)
    from factory.supervisor.lease import LeaseError
    with pytest.raises(LeaseError): m.run(job(tmp_path),tmp_path/'job.json',repo_root=tmp_path)
    assert not Path(job(tmp_path)['staging']).exists()


def test_job_attestation_cannot_bind_only_one_glb(tmp_path,monkeypatch):
    m=stage(); j=job(tmp_path); jp=tmp_path/'job.json'; jp.write_text(json.dumps(j))
    from factory.supervisor.attest import SOURCE_ENV
    monkeypatch.setenv(SOURCE_ENV,str(tmp_path/'raw.glb'))
    with pytest.raises(m.Refused,match='job'): m.verify_attested_job(j,jp)


def test_job_changed_after_parse_refuses(tmp_path,monkeypatch):
    m=stage(); j=job(tmp_path); jp=tmp_path/'job.json'; jp.write_text(json.dumps(j))
    from factory.supervisor.attest import SOURCE_ENV
    monkeypatch.setenv(SOURCE_ENV,str(jp))
    altered=copy.deepcopy(j); altered['acceptance']['normal_surface']['cage_extrusion']=.02
    with pytest.raises(m.Refused,match='changed'): m.verify_attested_job(altered,jp)


def test_missing_registered_product_refuses_before_bpy_or_output(tmp_path,monkeypatch):
    m=stage(); j=job(tmp_path); jp=tmp_path/'job.json'; jp.write_text(json.dumps(j))
    from factory.supervisor.attest import SOURCE_ENV
    monkeypatch.setenv(SOURCE_ENV,str(jp))
    # Only the external transaction boundary is replaced. The real product
    # authority resolver must still reject this unregistered temporary repo.
    monkeypatch.setattr(m,'assert_inherited_transaction',lambda stage:'unit-lease')
    with pytest.raises(m.Refused,match='registered two-source'):
        m.run(j,jp,repo_root=tmp_path)
    assert not Path(j['staging']).exists()


def test_command_refusal_is_nonzero_and_creates_no_output(tmp_path):
    m=stage(); j=job(tmp_path); jp=tmp_path/'job.json'; jp.write_text(json.dumps(j))
    import os
    env=os.environ.copy(); env.pop('AF_BLENDER_TRANSACTION',None)
    result=subprocess.run([sys.executable,'-B',m.__file__,'--job',str(jp)],env=env,capture_output=True,text=True)
    assert result.returncode!=0
    assert not Path(j['staging']).exists()


def target_glb(tmp_path, edit=None):
    def change(d):
        d['materials'][0].pop('normalTexture'); d['textures'].pop(); d['images'].pop()
        if edit: edit(d)
    return glb(tmp_path,change)


def test_exact_two_map_target_keeps_source_arrays_and_payloads(tmp_path):
    m=stage(); path,digest=target_glb(tmp_path)
    t=m.load_target(path,digest)
    assert t['source_sha256']==digest
    assert t['indices'].tolist()==[[0,1,2]]
    assert t['used_vertices'].tolist()==[0,1,2]
    assert set(t['material_roles'])=={'base_color','metallic_roughness'}


@pytest.mark.parametrize('mutation',['hash','external_image','scene','normal_present','extension','no_normal','wrong_sampler'])
def test_target_input_ambiguity_fails_closed(tmp_path,mutation):
    m=stage()
    def edit(d):
        if mutation=='external_image': d['images'][0]={'uri':'unbound.png'}
        if mutation=='scene': d['scenes'][0]['nodes']=[]
        if mutation=='normal_present': d['materials'][0]['normalTexture']={'index':0}
        if mutation=='extension': d['nodes'][0]['extensions']={'unknown':{}}
        if mutation=='no_normal': d['meshes'][0]['primitives'][0]['attributes'].pop('NORMAL')
        if mutation=='wrong_sampler': d['samplers']=[{'wrapS':33071}]; d['textures'][0]['sampler']=0
    path,digest=target_glb(tmp_path,edit)
    with pytest.raises((m.Refused,RuntimeError)): m.load_target(path,'0'*64 if mutation=='hash' else digest)


def input_pair(tmp_path):
    j=job(tmp_path); sd=tmp_path/'source'; td=tmp_path/'target'; sd.mkdir(); td.mkdir()
    source,ssha=glb(sd); target,tsha=target_glb(td)
    j['construction_source']['source'].update(path=str(source),sha256=ssha)
    j['construction_source']['target'].update(path=str(target),sha256=tsha)
    import hashlib
    j['acceptance']['normal_surface']['source_selection']['normal_image_sha256']=hashlib.sha256(b'synthetic-image-\x02').hexdigest()
    return j


def test_input_normal_role_hash_is_checked_not_just_container_sha(tmp_path):
    m=stage(); j=input_pair(tmp_path)
    source,target=m._inputs(j,tmp_path)
    assert len(source['image_hashes'])==3 and len(target['image_hashes'])==2
    j['acceptance']['normal_surface']['source_selection']['normal_image_sha256']='f'*64
    with pytest.raises(m.Refused,match='normal hash'): m._inputs(j,tmp_path)


def test_rays_cannot_exceed_whole_source_span(tmp_path):
    m=stage(); j=input_pair(tmp_path)
    # Fixture unused vertex at [9,9,9] must not inflate the permitted reach.
    j['acceptance']['normal_surface']['max_ray_distance']=2.
    with pytest.raises(m.Refused,match='span'): m._inputs(j,tmp_path)


def import_snapshot(data):
    # Actual relay_normal_roundtrip snapshot shape: uv_render is a LIST.
    return dict(positions=np.array([[0,0,0],[1,0,0],[0,0,1]],dtype=np.float32),
                loop_vertices=np.array([0,1,2]), polygon_loop_start=np.array([0]),
                polygon_loop_total=np.array([3]), matrix_world=np.eye(4),
                uv_layers={'UVMap':np.array([[0,np.float32(1)-np.float32(.1)],
                    [1,np.float32(1)-np.float32(.2)],[0,np.float32(1)-np.float32(.7)]],dtype=np.float32)},
                uv_active='UVMap',uv_render=['UVMap'])


def test_real_snapshot_render_uv_inventory_is_accepted(tmp_path):
    m=stage(); path,digest=target_glb(tmp_path); data=m.load_target(path,digest)
    m.verify_geometry_arrays(data,import_snapshot(data))


@pytest.mark.parametrize('damage',['uv','faces','positions','loop_start','world','render_uv'])
def test_import_array_changes_refuse(tmp_path,damage):
    m=stage(); path,digest=target_glb(tmp_path); data=m.load_target(path,digest); snap=import_snapshot(data)
    if damage=='uv': snap['uv_layers']['UVMap'][0,0]+=.1
    if damage=='faces': snap['loop_vertices']=np.array([0,2,1])
    if damage=='positions': snap['positions'][0,0]=.1
    if damage=='loop_start': snap['polygon_loop_start'][0]=1
    if damage=='world': snap['matrix_world'][0,3]=1
    if damage=='render_uv': snap['uv_render']=[]
    with pytest.raises(m.Refused): m.verify_geometry_arrays(data,snap)


@pytest.mark.parametrize('changed',['source','target','job'])
def test_postflight_rehash_refuses_any_bound_input_change(tmp_path,changed):
    m=stage(); j=input_pair(tmp_path); source,target=m._inputs(j,tmp_path)
    jp=tmp_path/'job.json'; jp.write_text(json.dumps(j)); launch={'path':str(jp),'sha256':m.sha(jp)}
    m._rehash(source,target,launch)
    p={'source':Path(source['path']),'target':Path(target['path']),'job':jp}[changed]
    p.write_bytes(p.read_bytes()+b' ')
    with pytest.raises(m.Refused,match='changed'): m._rehash(source,target,launch)


def rgba(value):
    result=np.zeros((2,3,4)); result[...,:3]=np.array(value)[...,None]; result[...,3]=1
    return result


def test_coverage_denominator_excludes_blank_atlas_and_preserves_misses():
    m=stage(); coverage=rgba([[1,1,0],[1,.5,0]]); hit=rgba([[1,0,0],[.5,.5,0]])
    normals=np.tile([.5,.5,1,1],(2,3,1))
    r=m.evaluate_coverage(coverage,hit,normals)
    assert r['covered_interior_texels']==3
    assert r['confirmed_hit_texels']==1
    assert r['miss_texels']==1
    assert r['ambiguous_hit_texels']==1
    assert r['partial_footprint_texels']==1
    assert r['confirmed_hit_fraction_of_interior']==pytest.approx(1/3)
    assert r['status']=='DIAGNOSTIC_MISSES_OR_AMBIGUITY'
    assert r['acceptance_gate'] is False and r['correct_surface_correspondence']=='UNVERIFIED'
    assert m.decode_mask(r['masks']['miss']).tolist()==[[False,True,False],[False,False,False]]


def test_coverage_all_hit_is_not_avatar_acceptance():
    m=stage(); full=rgba([[1,1,0],[1,1,0]])
    r=m.evaluate_coverage(full,full,np.tile([.5,.5,1,1],(2,3,1)))
    assert r['status']=='DIAGNOSTIC_COVERAGE_OBSERVED'
    assert r['confirmed_hit_fraction_of_interior']==1
    assert r['acceptance_gate'] is False


@pytest.mark.parametrize('damage',['empty','nan','shape','colored','invalid_normal'])
def test_coverage_cannot_report_green_for_invalid_measurement(damage):
    m=stage(); a=rgba([[1,1,0],[1,1,0]]); hit=a.copy(); n=np.tile([.5,.5,1,1],(2,3,1))
    if damage=='empty': a[...,:3]=0
    if damage=='nan': hit[0,0,0]=np.nan
    if damage=='shape': hit=hit[:1]
    if damage=='colored': hit[0,0,0]=0
    if damage=='invalid_normal': n[0,0,:3]=0
    if damage=='invalid_normal':
        r=m.evaluate_coverage(a,hit,n)
        assert r['invalid_normal_on_hit_texels']==1 and r['status']=='DIAGNOSTIC_MISSES_OR_AMBIGUITY'
    else:
        with pytest.raises(m.Refused): m.evaluate_coverage(a,hit,n)


def test_normal_buffer_is_byte_but_measurement_buffers_keep_float_precision():
    m=stage()
    class Pixels:
        def foreach_set(self,values): self.values=np.array(values)
    class Images:
        def new(self,name,**kwargs):
            return SimpleNamespace(name=name,is_float=kwargs['float_buffer'],pixels=Pixels(),
                                   colorspace_settings=SimpleNamespace(name=''),update=lambda:None)
    bpy=SimpleNamespace(data=SimpleNamespace(images=Images()))
    normal,hits,footprint=m._bake_images(bpy,64)
    assert normal.is_float is False
    assert hits.is_float is True and footprint.is_float is True
    assert all(image.colorspace_settings.name=='Non-Color' and not image.pixels.values.any()
               for image in (normal,hits,footprint))


def test_saved_normal_requires_actual_eight_bit_rgb_png(tmp_path):
    from PIL import Image
    m=stage(); path=tmp_path/'normal.png'
    Image.new('RGBA',(64,64),(128,128,255,255)).save(path)
    assert m.verify_normal_png(path,64)=={'width':64,'height':64,'bit_depth':8,'color_type':6}
    Image.new('I;16',(64,64),32000).save(path)
    with pytest.raises(m.Refused,match='eight-bit'): m.verify_normal_png(path,64)


@pytest.mark.parametrize('damage',['dimensions','grayscale','truncated'])
def test_invalid_png_header_refuses_readback(tmp_path,damage):
    from PIL import Image
    m=stage(); path=tmp_path/'normal.png'
    Image.new('L' if damage=='grayscale' else 'RGB', (32,64) if damage=='dimensions' else (64,64)).save(path)
    if damage=='truncated': path.write_bytes(path.read_bytes()[:16])
    with pytest.raises(m.Refused): m.verify_normal_png(path,64)
