"""Host controls for a source-bound functional face; no simulated Blender PASS."""
from importlib import import_module
import copy
import numpy as np
import pytest

def stage(): return import_module('blender_scripts.authoring.relay_face_prepare')

def sheet():
    v=np.array([[-1.,-1.,0.],[1.,-1.,0.],[1.,1.,0.],[-1.,1.,0.]])
    f=np.array([[0,1,2],[0,2,3]])
    return v,f,np.tile([0.,0.,1.],(4,1)),(v[:,:2]+1)/2

def test_triangle_cut_preserves_surface_uv_and_has_exact_seam():
    m=stage();v,f,n,uv=sheet()
    segments=[{'face':0,'bary':[[.5,0,.5],[0,.5,.5]],'points':[1,2]},
              {'face':1,'bary':[[.5,0,.5],[.5,.5,0]],'points':[0,1]}]
    xyz=np.array([[-1.,0,0],[0.,0,0],[1.,0,0]])
    r=m.subdivide_cut(v,f,n,uv,segments,xyz)
    assert np.array_equal(r['positions'][:4],v)
    assert np.allclose(r['uv'],(r['positions'][:,:2]+1)/2)
    assert np.allclose(r['normals'],[0,0,1])
    area=np.linalg.norm(np.cross(r['positions'][r['faces'][:,1]]-r['positions'][r['faces'][:,0]],r['positions'][r['faces'][:,2]]-r['positions'][r['faces'][:,0]]),axis=1).sum()/2
    assert area==pytest.approx(4.)
    assert len(r['seam_geometric_ids'])==3
    assert len(r['faces'])>len(f)

def test_cut_refuses_wrong_reconstructed_point():
    m=stage();v,f,n,uv=sheet()
    with pytest.raises(m.Refused,match='reconstruct'):
        m.subdivide_cut(v,f,n,uv,[{'face':0,'bary':[[.5,0,.5],[0,.5,.5]],'points':[0,1]}],np.array([[0,0,1],[1,0,0],[0,1,0]]))

def test_slit_duplicates_lower_fan_without_changing_neutral_surface():
    m=stage()
    v=np.array([[-1.,0,0],[0.,0,0],[1.,0,0],[-1.,1,0],[0.,1,0],[1.,1,0],[-1.,-1,0],[0.,-1,0],[1.,-1,0]])
    f=np.array([[0,1,4],[0,4,3],[1,2,5],[1,5,4],[6,7,1],[6,1,0],[7,8,2],[7,2,1]])
    n=np.tile([0.,0.,1.],(len(v),1));uv=v[:,:2].copy()
    r=m.split_slit(v,f,n,uv,[0,1,2],up=[0,1,0])
    assert np.array_equal(r['positions'][r['faces']],v[f])
    assert np.array_equal(r['uv'][r['faces']],uv[f])
    assert r['upper'][1]!=r['lower'][1]
    assert r['upper'][0]==r['lower'][0] and r['upper'][-1]==r['lower'][-1]

def test_slit_refuses_nonedge_or_nonmanifold():
    m=stage();v,f,n,uv=sheet()
    for path in ([0,1,3],[0,2,1,0]):
        with pytest.raises(m.Refused):m.split_slit(v,f,n,uv,path,up=[0,1,0])

def test_eye_boundary_requires_single_oriented_cycle():
    m=stage()
    assert len(m.boundary_loop(np.array([[0,1,2],[0,2,3]])))==4
    with pytest.raises(m.Refused):m.boundary_loop(np.array([[0,1,2],[3,4,5]]))
    with pytest.raises(m.Refused):m.boundary_loop(np.array([[0,1,2],[0,1,3]]))

def test_strict_composition_includes_all_visemes_and_refuses_missing_atomic():
    m=stage();names=set().union(*(r.keys() for r in m.shapelib.VISEMES.values()))
    atoms={name:np.full((3,3),.001*(i+1)) for i,name in enumerate(sorted(names))}
    shapes=m.compose_visemes(atoms)
    assert list(shapes)==['vrc.v_'+n for n in m.shapelib.VISEME_ORDER]
    assert np.any(shapes['vrc.v_sil'])
    del atoms['TongueOut']
    with pytest.raises(m.Refused,match='missing'):m.compose_visemes(atoms)

def test_geometry_weights_cannot_bleed_across_unconnected_close_layers():
    m=stage()
    v=np.array([[0.,0,0],[1.,0,0],[0,1.,0],[0.,0,.0001],[1.,0,.0001],[0,1.,.0001]])
    f=np.array([[0,1,2],[3,4,5]])
    w=m.geodesic_weight(v,f,[0],2.)
    assert w[0]==1 and np.all(w[3:]==0)

def test_closed_lid_path_stays_on_declared_front_curve():
    m=stage();v=np.array([[-1.,0,0],[0,1.,0],[1.,0,0],[0,-1.,0]])
    d=m.close_lid_delta(v,[0,1,2,3],np.ones(4),center=[0,0,0],axis=[1,0,0],up=[0,1,0],forward=[0,0,1],front=.01)
    assert np.max(np.abs((v+d)[:,1]))<1e-12
    assert np.all((v+d)[[1,3],2]>.0)

def test_authority_refuses_before_import_or_source_read(monkeypatch,tmp_path):
    m=stage()
    monkeypatch.setattr(m,'assert_inherited_transaction',lambda *_: (_ for _ in ()).throw(RuntimeError('no lease')))
    with pytest.raises(RuntimeError,match='no lease'):m.run({},tmp_path/'job.json')


def test_generated_oral_surface_has_nonzero_triangles_and_bounded_extent():
    m=stage();a=m.ellipsoid([0,0,0],[.02,.004,.01],segments=12,rings=6)
    tri=a['positions'][a['faces']]
    assert np.all(np.linalg.norm(np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0]),axis=1)>1e-12)
    assert np.max(np.abs(a['positions']),axis=0)==pytest.approx([.02,.004,.01])

def test_triangle_cut_handles_interior_endpoint_and_kink_without_losing_area():
    m=stage();v=np.array([[0.,0,0],[2.,0,0],[0,2.,0]]);f=np.array([[0,1,2]]);n=np.tile([0,0,1.],(3,1));uv=v[:,:2]
    q=np.array([[0.,.5,0],[.5,.5,0],[1.,1.,0]])
    r=m.subdivide_cut(v,f,n,uv,[{'face':0,'bary':[[.75,0,.25],[.5,.25,.25]],'points':[0,1]}, {'face':0,'bary':[[.5,.25,.25],[0,.5,.5]],'points':[1,2]}],q)
    tri=r['positions'][r['faces']]
    assert np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])[:,2].sum()/2==pytest.approx(2.)
    assert np.allclose(r['uv'],r['positions'][:,:2])

def test_packet_refuses_stale_input_or_nonfinite_authored_pivot(tmp_path):
    m=stage()
    with pytest.raises(m.Refused):m.validate_packet({'schema':'wrong'}, {})


def test_normal_motion_corner_dupes_use_identical_weights():
    m=stage();v=np.array([[0.,0,0],[1,0,0],[0,1.,0],[0.,0,0],[0,1.,0],[-1,0,0]])
    f=np.array([[0,1,2],[3,4,5]])
    w=m.geodesic_weight(v,f,[1],3.)
    assert w[0]==w[3] and w[2]==w[4] and w[5]>0
    sides=np.array([1,0,0,2,0,0]);w=m.geodesic_weight(v,f,[0],.5,sides=sides)
    assert w[0]==1 and w[3]==0

def face_fixture():
    xs=np.linspace(-.08,.08,17);ys=np.linspace(.65,.85,21)
    v=np.array([[x,y,.05] for y in ys for x in xs]);f=[]
    for j in range(20):
        for i in range(16):
            a=j*17+i;f.extend([[a,a+1,a+18],[a,a+18,a+17]])
    f=np.array(f);target=dict(positions=v,indices=f,normals=np.tile([0,0,1.],(len(v),1)),uv=np.column_stack(((v[:,0]+.08)/.16,(v[:,1]-.65)/.2)),source_sha256='a'*64)
    g,inv=np.unique(v,axis=0,return_inverse=True);path=[7*17+i for i in range(6,11)];segments=[]
    for k,(a,b) in enumerate(zip(path[:-1],path[1:])):
        fi=int(np.flatnonzero(np.any(f==a,axis=1)&np.any(f==b,axis=1))[0]);row=f[fi]
        segments.append(dict(face=fi,bary=[np.eye(3)[list(row).index(a)].tolist(),np.eye(3)[list(row).index(b)].tolist()],points=[k,k+1]))
    eyes={}
    for side,ix in (('right',3),('left',11)):
        faces=[]
        for j in range(14,16):
            for i in range(ix,ix+2):faces.extend([2*(j*16+i),2*(j*16+i)+1])
        center=v[f[faces]].mean(axis=(0,1));edges=np.vstack([inv[f[faces]][:,[0,1]],inv[f[faces]][:,[1,2]],inv[f[faces]][:,[2,0]]]);un,ct=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
        eyes[side]=dict(target_face_ids=faces,target_geometric_boundary=np.unique(un[ct==1]).tolist(),center=center.tolist(),axis=[1,0,0],up=[0,1,0],forward=[0,0,1],pivot=(center+[0,0,-.01]).tolist(),radius=.015,width=.02,height=.02,closure_front=.0503,falloff=.014,gaze_degrees=6.)
    c=v[path].mean(0)
    p=dict(schema='af-relay-face-parameters/1',status='AUTHORED_TECHNICAL_PROPOSAL_NOT_VISUAL_APPROVAL',acceptance_gate=False,target={'sha256':'a'*64},eyes=eyes,mouth=dict(width=.04,cut_segments=segments,cut_points=v[path].tolist(),center=c.tolist(),jaw_pivot=(c+[0,.012,-.02]).tolist(),jaw_axis=[1,0,0],jaw_angle_degrees=16.,falloff=.025,cavity_depth=.012,motion=.0018))
    return target,p

def test_complete_host_face_has_speech_blink_parts_and_protected_neutral():
    m=stage();target,p=face_fixture();r=m.compile_face(target,p);body=r['body']
    assert {'left','right'}==set(r['eyes'])
    assert {'Blink','LookUp','LookDown','exp_happy','exp_sad'}<=set(body['shapes'])
    assert all(np.any(body['shapes']['vrc.v_'+name]) for name in m.shapelib.VISEME_ORDER)
    assert np.array_equal(body['positions'][:len(target['positions'])],target['positions'])
    assert r['report']['aa_lip_gap_target_units']['min']>0
    assert all(row['margin_max_closed_vertical_error']<1e-8 for row in r['report']['lid_margin_checks'].values())
    used=np.concatenate([body['source_face'][body['source_face']>=0]]+[np.array(e['source_face_ids']) for e in r['eyes'].values()])
    assert set(used)==set(range(len(target['indices'])))

@pytest.mark.parametrize('damage',['hash','nan','eye_overlap','eye_boundary','jaw_angle'])
def test_real_packet_validation_refuses_bad_authoring_inputs(damage):
    m=stage();target,p=face_fixture()
    if damage=='hash':p['target']['sha256']='b'*64
    if damage=='nan':p['mouth']['jaw_pivot'][0]=float('nan')
    if damage=='eye_overlap':p['eyes']['left']=copy.deepcopy(p['eyes']['right'])
    if damage=='eye_boundary':p['eyes']['left']['target_geometric_boundary'].pop()
    if damage=='jaw_angle':p['mouth']['jaw_angle_degrees']=180
    with pytest.raises(m.Refused):m.validate_packet(p,target)

def test_job_binding_refuses_stale_parameters_and_existing_output(tmp_path):
    m=stage();root=tmp_path
    for name in ('raw.glb','target.glb','params.json'):(root/name).write_text(name)
    bound={k:dict(path=name,sha256=m.sha(root/name)) for k,name in (('source','raw.glb'),('target','target.glb'),('parameters','params.json'))}
    for k in ('source','target'):bound[k]['objects']=['node-0.mesh-0.primitive-0']
    bound.update(schema='af-relay-face-sources/1',operation='FUNCTIONAL_FACE_PREPARE')
    job=dict(derivation='FUNCTIONAL_FACE_PREPARATION',construction_source=bound,staging='builds/_work/relay/face-1',operation_id='face-1',lineage_id='relay',action='face-prepare',acceptance={'functional_face':{'diagnostic_only':True,'preserve_neutral_exterior':True,'normal_error_max':.0002}})
    paths=m.bound_paths(job,root)
    assert paths['candidate'].name=='face.blend'
    (root/'params.json').write_text('changed')
    with pytest.raises(m.Refused,match='hash'):m.bound_paths(job,root)
    bound['parameters']['sha256']=m.sha(root/'params.json');paths['staging'].mkdir(parents=True)
    with pytest.raises(m.Refused,match='fresh'):m.bound_paths(job,root)

def test_job_cannot_claim_runtime_pass_or_relax_normal_tolerance(tmp_path):
    m=stage()
    with pytest.raises(m.Refused):m.bound_paths({'derivation':'FUNCTIONAL_FACE_PREPARATION','construction_source':{},'acceptance':{'functional_face':{'diagnostic_only':False,'normal_error_max':1}}},tmp_path)

def test_point_normal_values_preserve_tiny_components_without_short_quantization():
    m=stage();n=np.array([[1.,1e-7,0.],[0.,0.,-1.]])
    a=m.point_normal_values(n)
    assert a.dtype==np.float32 and a[0,2]!=0 and a[1,1]==1
    with pytest.raises(m.Refused):m.point_normal_values([[0,0,0]])


def test_continuous_source_normals_join_uv_copies_without_moving_surface():
    m=stage()
    v=np.array([[0.,0,0],[1,0,0],[0,1,0],[0.,0,0],[0,1,0],[-1,0,1]])
    f=np.array([[0,1,2],[3,4,5]])
    n=np.tile([0.,0,1],(6,1));before=v.copy()
    out=m.continuous_source_normals(v,f,n)
    assert np.array_equal(v,before)
    assert np.array_equal(out[0],out[3]) and np.array_equal(out[2],out[4])
    assert out[0]==pytest.approx(np.array([1.,0,2])/np.sqrt(5))
    assert np.linalg.norm(out,axis=1)==pytest.approx(np.ones(6))


def test_continuous_source_normals_refuse_cancelling_surface():
    m=stage();v,f,n,_=sheet()
    with pytest.raises(m.Refused,match='undefined'):
        m.continuous_source_normals(v,np.vstack([f,f[:,::-1]]),n)


def test_source_normal_correction_is_explicit_and_preserves_all_geometry_and_shapes():
    m=stage();target,p=face_fixture();target['normals'][:]=[.3,0,np.sqrt(.91)]
    before=m.compile_face(target,p)
    p['source_normal_policy']='EXACT_POSITION_AREA_WEIGHTED'
    after=m.compile_face(target,p)
    for key in ('positions','faces','uv','materials'):
        assert np.array_equal(before['body'][key],after['body'][key])
    for key in before['body']['shapes']:
        assert np.array_equal(before['body']['shapes'][key],after['body']['shapes'][key])
    assert not np.array_equal(before['body']['normals'],after['body']['normals'])
    assert np.allclose(after['body']['normals'][:len(target['positions'])],[0,0,1])
    assert np.all(target['normals'][:,0]==.3)
    p['source_normal_policy']='UNKNOWN'
    with pytest.raises(m.Refused,match='normal policy'):m.compile_face(target,p)

def test_new_cavity_faces_oppose_open_lip_surface_edges():
    m=stage();target,p=face_fixture();r=m.compile_face(target,p);b=r['body'];v=b['positions']+b['shapes']['JawOpen']
    _,inv=np.unique(v,axis=0,return_inverse=True);rows={}
    for fi,tri in enumerate(inv[b['faces']]):
        for a,z in zip(tri,np.roll(tri,-1)):rows.setdefault(tuple(sorted((int(a),int(z)))),[]).append((fi,int(a),int(z)))
    paired=[rr for rr in rows.values() if len(rr)==2 and (b['source_face'][rr[0][0]]<0)!=(b['source_face'][rr[1][0]]<0)]
    assert paired
    assert all(a[1:]==c[1:][::-1] for a,c in paired)


def test_report_preserves_imported_graph_not_only_same_texture_bytes():
    m=stage();baseline=[{'nodes':[{'name':'Base','type':'TEX_IMAGE','inputs':{}}],
                        'images':[{'sha256':'a'*64,'colorspace':'sRGB'}],
                        'links':[['Base','Color','Shader','Base Color']]}]
    rows={name:{'materials':copy.deepcopy(baseline)+[{'new':'interior'}]} for name in ('Relay_Body','Relay_LeftEye','Relay_RightEye')}
    assert m.verify_material_preservation(baseline,rows)==baseline
    rows['Relay_LeftEye']['materials'][0]['links']=[]
    with pytest.raises(m.Refused,match='material graph'):
        m.verify_material_preservation(baseline,rows)
    with pytest.raises(m.Refused,match='imported material'):
        m.verify_material_preservation([],rows)


def test_face_topology_hash_has_explicit_cross_numpy_integer_encoding():
    m=stage();indices=np.array([[0,2,1],[2,3,1]])
    expected=m.importer.array_hash(indices.astype('<i8'))
    assert m.face_index_hash(indices.astype(np.int32))==expected
    assert m.face_index_hash(indices.astype(np.int64))==expected
    changed=indices.copy();changed[0,1:]=changed[0,1:][::-1]
    assert m.face_index_hash(changed)!=expected


def test_report_measurement_precision_does_not_change_array_validation():
    m=stage()
    assert m.report_measurement(3.642919299551295e-17)==m.report_measurement(3.8559181338761117e-17)==0.
    assert m.report_measurement(5.160802341031001e-17)==m.report_measurement(5.165349757456142e-17)==0.
    assert m.report_measurement(.004810811192908715)==.004810811193
    assert m.report_measurement(2e-12)==2e-12
    with pytest.raises(m.Refused):m.report_measurement(float('nan'))
    target,p=face_fixture();compiled=m.compile_face(target,p)
    assert compiled['report']['measurement_resolution_target_units']==1e-12
    assert compiled['report']['aa_lip_gap_target_units']['min']>0


def test_blink_full_closure_collapses_bound_painted_fragment_without_neutral_change():
    m=stage();target,p=face_fixture();old=m.compile_face(target,p)
    e=p['eyes']['right'];face=e['target_face_ids'][0]-32
    ids=np.unique(target['indices'][[face]]).tolist()
    e['blink_full_closure_target_vertices']=ids
    e['blink_mask_target_faces']=[face]
    new=m.compile_face(target,p);b=new['body'];closed=b['positions']+b['shapes']['Blink']
    assert np.array_equal(b['positions'],old['body']['positions'])
    assert np.array_equal(b['faces'],old['body']['faces']) and np.array_equal(b['uv'],old['body']['uv'])
    assert np.max(np.abs((closed[ids]-e['center'])@np.asarray(e['up'])))<1e-10
    before=old['body']['positions']+old['body']['shapes']['Blink']
    assert np.max(np.abs((before[ids]-e['center'])@np.asarray(e['up'])))>1e-4
    assert np.array_equal(b['shapes']['vrc.v_aa'],old['body']['shapes']['vrc.v_aa'])
    assert np.array_equal(b['shapes']['LookUp'],old['body']['shapes']['LookUp'])


@pytest.mark.parametrize('damage',['foreign_vertex','far_vertex','missing_face_pin'])
def test_bad_blink_fragment_mask_refuses(damage):
    m=stage();target,p=face_fixture();e=p['eyes']['right'];face=e['target_face_ids'][0]-32
    e['blink_full_closure_target_vertices']=np.unique(target['indices'][[face]]).tolist();e['blink_mask_target_faces']=[face]
    if damage=='foreign_vertex':e['blink_full_closure_target_vertices'].append(len(target['positions'])+1)
    if damage=='far_vertex':e['blink_full_closure_target_vertices'].append(0)
    if damage=='missing_face_pin':e.pop('blink_mask_target_faces')
    with pytest.raises(m.Refused):m.compile_face(target,p)

def lid_packet_for_fixture(target,e):
    # Two independently supported planar strips, source coordinates/UV derived
    # from exact triangles. Geometry and sampled skin use different positions.
    v=target['positions'];f=target['indices'];c=np.asarray(e['center'])
    def address(xy):
        for fi,ids in enumerate(f):
            q=v[ids,:2];bc=np.r_[np.linalg.solve(np.stack((q[0]-q[2],q[1]-q[2]),1),xy-q[2]),0.];bc[2]=1-bc[:2].sum()
            if bc.min()>=-1e-9:return {'target_face':int(fi),'barycentric':bc.tolist()}
        raise AssertionError('fixture support missing')
    panels={}
    for part,sign in [('upper',1),('lower',-1)]:
        geom=[];tex=[]
        for col,x in enumerate(np.linspace(c[0]-.011,c[0]+.011,5)):
            for row,t in enumerate(np.linspace(0,1,4)):
                geom.append(address(np.array([x,c[1]+sign*.011*(1-t)])))
                tex.append(address(np.array([x,c[1]+sign*(.012+.001*t)])))
        panels[part]={'surface_support':geom,'skin_uv_support':tex}
    return {'schema':'af-source-supported-lid-panels/1','columns':5,'rows':4,'open_compression':.015,'retraction':.0015,'clearance':.0005,'border_inset':.0003,'panels':panels}


def test_functional_lid_panels_retract_without_pulling_source_brow():
    m=stage();target,p=face_fixture();old=m.compile_face(target,p)
    for e in p['eyes'].values():e['functional_lids']=lid_packet_for_fixture(target,e)
    new=m.compile_face(target,p);a=old['body'];b=new['body'];n=len(a['positions'])
    assert len(b['positions'])>n
    assert np.array_equal(b['positions'][:n],a['positions'])
    assert np.array_equal(b['faces'][:len(a['faces'])],a['faces'])
    assert np.array_equal(b['uv'][:n],a['uv'])
    assert np.array_equal(b['shapes']['Blink'][:n],np.zeros_like(a['positions']))
    assert np.array_equal(b['shapes']['vrc.v_aa'][:n],a['shapes']['vrc.v_aa'])
    assert np.array_equal(b['shapes']['LookUp'][:n],a['shapes']['LookUp'])
    for side,check in new['report']['lid_margin_checks'].items():
        assert check['method']=='SOURCE_SUPPORTED_MOVING_LID_PANELS'
        assert check['original_body_blink_vertices']==0
        assert check['all_sampled_poses']['nonpositive_oriented_triangles']==0
        assert check['runtime_closure']=='UNVERIFIED'
    for e in p['eyes'].values():
        r=m.compile_lid_panels(target,e);forward=np.asarray(e['forward'])
        assert np.all(r['positions']@forward < .05)
        assert (r['closed_positions']@forward).max()>.05
        assert np.all(r['normals']@forward>0)


@pytest.mark.parametrize('damage',['foreign_support','bad_bary','too_far','no_skin_support','mixed_old_mask','bad_dimensions','retraction','reverse_grid'])
def test_functional_lid_packet_refuses_bad_support_or_shape(damage):
    m=stage();target,p=face_fixture()
    for eye in p['eyes'].values():eye['functional_lids']=lid_packet_for_fixture(target,eye)
    e=p['eyes']['right'];packet=e['functional_lids']
    if damage=='foreign_support':packet['panels']['upper']['surface_support'][0]['target_face']=len(target['indices'])
    if damage=='bad_bary':packet['panels']['upper']['surface_support'][0]['barycentric']=[1,1,1]
    if damage=='too_far':packet['panels']['upper']['skin_uv_support'][0]={'target_face':0,'barycentric':[1,0,0]}
    if damage=='no_skin_support':packet['panels']['upper'].pop('skin_uv_support')
    if damage=='mixed_old_mask':e['blink_full_closure_target_vertices']=[0]
    if damage=='bad_dimensions':packet['columns']=1000
    if damage=='retraction':packet['retraction']=1
    if damage=='reverse_grid':packet['panels']['upper']['surface_support'][8:12]=packet['panels']['upper']['surface_support'][4:8]
    with pytest.raises(m.Refused):m.compile_face(target,p)


def test_lid_checks_every_added_face_through_partial_blinks():
    m=stage();target,p=face_fixture();e=p['eyes']['right'];e['functional_lids']=lid_packet_for_fixture(target,e)
    r=m.compile_lid_panels(target,e);v=r['positions'];d=r['closed_positions']-v;faces=r['faces'];forward=np.asarray(e['forward'])
    for factor in np.linspace(0,1,9):
        tri=(v+d*factor)[faces];gn=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
        assert (gn@forward>1e-12).all()
    assert r['checks']['all_sampled_poses']['poses']==[i/8 for i in range(9)]
    assert r['checks']['all_sampled_poses']['triangles_per_pose']==len(faces)

def test_lid_uv_split_never_interpolates_across_source_atlas_seam():
    m=stage();target,p=face_fixture()
    # Render-index seams can place neighboring skin triangles in distant atlas
    # islands. The new lid must split there, not draw a stripe through the atlas.
    source=copy.deepcopy(target);source['positions']=target['positions'][target['indices']].reshape(-1,3);source['normals']=target['normals'][target['indices']].reshape(-1,3)
    source['uv']=target['uv'][target['indices']].reshape(-1,2);source['indices']=np.arange(len(source['positions'])).reshape(-1,3)
    for i in range(len(source['indices'])):
        source['uv'][source['indices'][i],0]+=10*(i%2)
    e=p['eyes']['right'];e['functional_lids']=lid_packet_for_fixture(source,e);r=m.compile_lid_panels(source,e)
    assert r['checks']['added_triangles']>r['checks']['uv_grid_triangles']
    for ids,a in zip(r['faces'],r['checks']['skin_triangle_support']):
        src=source['uv'][source['indices'][a['target_skin_face']]];expected=np.asarray(a['skin_barycentric'])@src
        assert np.allclose(r['uv'][ids],expected,atol=1e-10,rtol=0)
        assert np.ptp(r['uv'][ids,0])<1
    _,inv=np.unique(np.round(r['closed_positions'],10),axis=0,return_inverse=True)
    for group in np.unique(inv):assert np.all(r['normals'][inv==group]==r['normals'][inv==group][0])


def test_lid_envelope_covers_source_bump_between_grid_stations():
    m=stage();target,p=face_fixture();e=p['eyes']['right'];e['functional_lids']=lid_packet_for_fixture(target,e)
    # A source peak within the eye domain but absent from the coarser grid.
    source=copy.deepcopy(target);centers=source['positions'][source['indices']].mean(1);local=centers-e['center']
    fi=int(np.flatnonzero((np.abs(local[:,0])<.004)&(local[:,1]>.002)&(local[:,1]<.009))[0]);old=source['indices'][fi];new=len(source['positions'])
    source['positions']=np.vstack((source['positions'],centers[fi]+[0,0,.0012]));source['uv']=np.vstack((source['uv'],source['uv'][old].mean(0)));source['normals']=np.vstack((source['normals'],[0,0,1]))
    source['indices']=np.vstack((np.delete(source['indices'],fi,axis=0),[[old[0],old[1],new],[old[1],old[2],new],[old[2],old[0],new]]))
    # Rebuild source support after changing the synthetic source, as real pins
    # require; the skin strip remains outside the synthetic bump.
    e['functional_lids']=lid_packet_for_fixture(source,e);r=m.compile_lid_panels(source,e)
    assert r['checks']['closed_source_envelope']['maximum_grid_lift_target_units']>0
    assert r['checks']['all_sampled_poses']['nonpositive_oriented_triangles']==0
    assert all(row['float32_nonpositive_triangles']==0 for row in r['checks']['all_sampled_poses']['rows'])

def test_closed_upper_lower_margins_share_source_envelope_lift():
    m=stage();target,p=face_fixture();e=p['eyes']['right'];source=copy.deepcopy(target)
    centers=source['positions'][source['indices']].mean(1);local=centers-e['center'];fi=int(np.flatnonzero((np.abs(local[:,0])<.004)&(local[:,1]>.002)&(local[:,1]<.009))[0]);old=source['indices'][fi];new=len(source['positions'])
    source['positions']=np.vstack((source['positions'],centers[fi]+[0,0,.0016]));source['uv']=np.vstack((source['uv'],source['uv'][old].mean(0)));source['normals']=np.vstack((source['normals'],[0,0,1]))
    source['indices']=np.vstack((np.delete(source['indices'],fi,axis=0),[[old[0],old[1],new],[old[1],old[2],new],[old[2],old[0],new]]))
    e['functional_lids']=lid_packet_for_fixture(source,e);r=m.compile_lid_panels(source,e)
    closed=r['closed_positions'];c=np.asarray(e['center']);seam=np.abs(closed[:,1]-c[1])<1e-10
    for x in np.linspace(c[0]-.011,c[0]+.011,5):
        at=seam&(abs(closed[:,0]-x)<1e-10);assert at.sum()>=2
        assert np.ptp(closed[at,2])<1e-10


def test_functional_lids_cannot_mix_with_old_other_side_collapse():
    m=stage();target,p=face_fixture();e=p['eyes']['right'];e['functional_lids']=lid_packet_for_fixture(target,e)
    with pytest.raises(m.Refused,match='bilateral'):m.compile_face(target,p)


def test_lid_pose_report_uses_exact_storage_endpoints_not_unstored_residuals():
    m=stage();opened=np.array([[.1,.2,.3],[.101,.2,.3],[.1,.20001,.3]])
    closed=opened.copy();closed[2,1]=.202
    altered=opened.copy();altered[2,1]+=2e-12
    assert np.array_equal(opened.astype(np.float32),altered.astype(np.float32))
    original=opened.copy();f=np.array([[0,1,2]])
    report=m.lid_storage_pose_report(opened,closed,f,[0,0,1])
    assert report==m.lid_storage_pose_report(altered,closed,f,[0,0,1])
    assert np.array_equal(opened,original)
    assert report['measurement_geometry']=='FLOAT32_ENDPOINTS_FLOAT64_LINEAR_INTERPOLATION'
    stored=opened.astype(np.float32).astype(float);end=closed.astype(np.float32).astype(float)
    expected=(end[2,1]-end[0,1])/(stored[2,1]-stored[0,1])
    assert report['rows'][-1]['max_area_vs_retracted']==m.report_measurement(expected)
    assert report['rows'][-1]['max_area_vs_retracted']!=m.report_measurement((closed[2,1]-closed[0,1])/(opened[2,1]-opened[0,1]))


@pytest.mark.parametrize('damage',['collapse','reverse','nonfinite'])
def test_lid_storage_report_refuses_actual_stored_degeneracy(damage):
    m=stage();v=np.array([[1.,1.,0.],[1.01,1.,0.],[1.,1.01,0.]])
    if damage=='collapse':v[2,1]=1.+1e-9
    if damage=='reverse':v[[1,2]]=v[[2,1]]
    if damage=='nonfinite':v[2,1]=float('nan')
    with pytest.raises(m.Refused):m.lid_storage_pose_report(v,v,np.array([[0,1,2]]),[0,0,1])


def test_functional_lid_reports_the_same_storage_measurement_it_exposes():
    m=stage();target,p=face_fixture();e=p['eyes']['right'];e['functional_lids']=lid_packet_for_fixture(target,e)
    r=m.compile_lid_panels(target,e)
    assert r['checks']['all_sampled_poses']==m.lid_storage_pose_report(r['positions'],r['closed_positions'],r['faces'],m.unit(e['forward']))


def frame_fixture():
    target,p=face_fixture()
    for e in p['eyes'].values():
        e['functional_lids']=lid_packet_for_fixture(target,e)
        e['functional_lids']['trajectory']='SOURCE_CLEARANCE_FRAMES_025_050_075_100'
        e['functional_lids']['retraction']=.0006
    return target,p


def test_intermediate_blink_keys_bind_exact_stored_frames_and_preserve_body():
    m=stage();target,p=frame_fixture();old=m.compile_face(target,face_fixture()[1]);r=m.compile_face(target,p);body=r['body'];n=len(old['body']['positions'])
    assert np.array_equal(body['positions'][:n],old['body']['positions'])
    assert np.array_equal(body['uv'][:n],old['body']['uv'])
    for name in old['body']['shapes']:
        if name not in ('Blink','exp_happy'):
            assert np.array_equal(body['shapes'][name][:n],old['body']['shapes'][name])
    c=r['report']['blink_frame_contract'];assert c['schema']=='af-relay-blink-frames/1'
    assert c['runtime_binding']=='NOT_BOUND' and c['acceptance_gate'] is False
    for weight,name in [(25,'AF_Blink_025'),(50,'AF_Blink_050'),(75,'AF_Blink_075'),(100,'Blink')]:
        row=next(x for x in c['frames'] if x['weight']==weight)
        assert row['source_shape']==name and np.any(body['shapes'][name])
        assert not np.any(body['shapes'][name][:n])
        assert row['coordinate_sha256']==m.importer.array_hash(m.importer.convert_positions(body['positions']+body['shapes'][name]))
    assert np.array_equal(body['shapes']['exp_happy'][n:],body['shapes']['AF_Blink_025'][n:]*(.12/.25))


def test_intermediate_blink_checks_intervals_including_neutral_to_quarter():
    m=stage();target,p=frame_fixture();e=p['eyes']['right'];r=m.compile_lid_panels(target,e)
    checks=r['checks']['closed_source_envelope'];assert checks['sampled_weights']==[i/16 for i in range(1,17)]
    assert checks['neutral_occlusion']['all_grid_faces_checked'] is True
    assert checks['minimum_sampled_source_clearance_target_units']>=.0002-2e-7
    assert checks['global_self_intersection']=='UNVERIFIED'
    assert r['checks']['all_sampled_poses']['poses']==[i/16 for i in range(17)]
    assert set(r['frame_positions'])=={25,50,75,100}


@pytest.mark.parametrize('damage',['unknown','unilateral'])
def test_intermediate_blink_refuses_unrecognized_or_mixed_trajectory(damage):
    m=stage();target,p=frame_fixture()
    if damage=='unknown':p['eyes']['right']['functional_lids']['trajectory']='SILENT_DRIVER'
    else:p['eyes']['right']['functional_lids'].pop('trajectory')
    with pytest.raises(m.Refused,match='trajectory|bilateral'):m.compile_face(target,p)


def test_intermediate_blink_clears_plane_at_early_interval_where_endpoint_only_does_not():
    m=stage();target,p=frame_fixture();e=p['eyes']['right'];r=m.compile_lid_panels(target,e)
    plane=float(target['positions'][0,2]);assert np.all(target['positions'][:,2]==plane)
    assert np.max(r['positions'][:,2])-plane<-.00009
    # Compare actual triangles only from the flat synthetic source's
    # the grid interior covered by the explicitly stated envelope scope.
    grid=[a['grid_face'] for a in r['checks']['skin_triangle_support']]
    interior=set()
    for panel in range(2):
        for i in range(1,3):
            for j in range(1,3):
                base=panel*24+(i*3+j)*2;interior.update((base,base+1))
    face_ids=[i for i,g in enumerate(grid) if g in interior]
    ids=np.unique(r['faces'][face_ids]);assert len(ids)>0
    assert np.min((r['positions']+(r['closed_positions']-r['positions'])/16)[ids,2])-plane<.0002
    poses={0:r['positions'],**r['frame_positions']}
    for factor in [i/16 for i in range(1,17)]:
        k=min(3,int(factor*4));alpha=factor*4-k
        pose=poses[k*25]+(poses[(k+1)*25]-poses[k*25])*alpha
        assert np.min(pose[ids,2])-plane>=.0002-1e-10


def test_intermediate_blink_storage_checks_middle_frame_not_only_endpoints():
    m=stage();v=np.array([[0.,0.,0.],[.01,0.,0.],[0.,.01,0.]])
    frames={k:v.copy() for k in (25,50,75,100)};frames[50][2,1]=-.01
    with pytest.raises(m.Refused,match='collapse or reverse'):
        m.lid_storage_pose_report(v,v,np.array([[0,1,2]]),[0,0,1],frames)


def test_intermediate_blink_refuses_excessive_neutral_adjustment():
    m=stage();target,p=frame_fixture();e=p['eyes']['right'];e['functional_lids']['retraction']=.003
    with pytest.raises(m.Refused,match='neutral new strip adjustment'):
        m.compile_lid_panels(target,e)
