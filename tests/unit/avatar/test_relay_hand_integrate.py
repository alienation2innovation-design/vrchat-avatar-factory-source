"""Pure hand integration controls, not a Blender or runtime verdict."""
import copy
import importlib
import numpy as np
import pytest


def stage():
    spec=importlib.util.find_spec('blender_scripts.authoring.relay_hand_integrate')
    assert spec is not None, 'measured hand integration compiler missing'
    return importlib.import_module(spec.name)


def tube(n=8,radius=1.,inner=None,shift=0.):
    theta=np.arange(n)*2*np.pi/n
    vertices=[];faces=[]
    for r in ([radius] if inner is None else [radius,inner]):
        for z in [-1.,.2,1.]:vertices.extend(np.c_[shift+r*np.cos(theta),r*np.sin(theta),np.full(n,z)])
    for shell in range(1 if inner is None else 2):
        for k in range(2):
            for i in range(n):
                a=shell*3*n+k*n+i;b=shell*3*n+k*n+(i+1)%n;c=b+n;d=a+n
                tris=[[a,b,c],[a,c,d]]
                faces.extend(tris if shell==0 else [t[::-1] for t in tris])
    if inner is None:
        for i in range(1,n-1):faces.extend([[0,i+1,i],[2*n,2*n+i,2*n+i+1]])
    else:
        for k in [0,2]:
            for i in range(n):
                a=k*n+i;b=k*n+(i+1)%n;c=b+3*n;d=a+3*n
                tris=[[a,b,c],[a,c,d]]
                faces.extend(tris if k==2 else [t[::-1] for t in tris])
    p=np.asarray(vertices,float);normal=p.copy();normal[:,0]-=shift;normal[:,2]=0;normal/=np.linalg.norm(normal,axis=1)[:,None]
    return {'POSITION':p,'NORMAL':normal,'TEXCOORD_0':p[:,:2].copy()},np.asarray(faces,np.int64)


def sample():
    a,f=tube();b,g=tube(shift=4.)
    attrs={k:np.concatenate([a[k],b[k]]) for k in a};faces=np.r_[f,g+len(a['POSITION'])]
    delta=np.zeros_like(attrs['POSITION']);delta[0]=[.01,.02,0]
    body={'positions':attrs['POSITION'],'normals':attrs['NORMAL'],'uv':attrs['TEXCOORD_0'],'faces':faces,
          'materials':np.zeros(len(faces),np.int64),'source_face':np.arange(len(faces)), 'shapes':{'vrc.v_aa':delta}}
    hand,h=tube(n=12,radius=.6,inner=.35)
    donor={'attributes':hand,'faces':h,'materials':np.zeros(len(h),np.int64),'source_face':np.arange(len(h))}
    sides={}
    for side,offset,ids in [('Left',0,list(range(len(f)))),('Right',4,list(range(len(f),len(faces))))]:
        matrix=np.eye(4);matrix[0,3]=offset
        if side=='Right':matrix[0,0]=-1
        sides[side]={'matrix':matrix.tolist(),'reflection':side=='Right','body_original_face_ids':ids,
          'origin':[offset,0,0],'normal':[0,0,1],'width_axis':[1,0,0],'donor_station_offset':.1}
    return attrs,faces.copy(),body,donor,sides


def test_actual_patch_mapping_refuses_changed_or_missing_source_face():
    _,f,b,_,_=sample();ids=[0,1]
    assert stage().map_source_faces(b,f,ids).tolist()==ids
    b['faces'][0]=b['faces'][0][::-1]
    with pytest.raises(stage().Refused,match='source face'):stage().map_source_faces(b,f,ids)


@pytest.mark.parametrize('kind',['missing','duplicate','foreign','float'])
def test_source_id_mapping_is_not_ordinal_guess(kind):
    _,f,b,_,_=sample();ids=[0,1]
    if kind=='missing':b['source_face'][0]=-1
    if kind=='duplicate':b['source_face'][2]=0
    if kind=='foreign':ids=[len(f)]
    if kind=='float':ids=[0.,1.]
    with pytest.raises(stage().Refused):stage().map_source_faces(b,f,ids)


def test_cut_interpolates_shape_delta_without_changing_original_rows():
    a,f,b,_,_=sample();cut=stage().cut_surface(b,np.arange(len(f)//2),[0,0,0],[0,0,1],keep_positive=False)
    np.testing.assert_array_equal(cut['surface']['shapes']['vrc.v_aa'][:len(a['POSITION'])],b['shapes']['vrc.v_aa'])
    for row in cut['provenance']['new_vertex_sources']:
        x,y=row['edge'];t=row['t']
        np.testing.assert_array_equal(cut['surface']['shapes']['vrc.v_aa'][row['vertex']],(1-t)*b['shapes']['vrc.v_aa'][x]+t*b['shapes']['vrc.v_aa'][y])


def test_two_different_count_rings_join_with_closed_consistent_topology():
    _,f,b,d,s=sample();out=stage().compile_hands(b,f,d,s)
    assert set(out['sides'])=={'Left','Right'}
    assert out['report']['topology_after']['boundary_edges']==0
    assert out['report']['topology_after']['overused_edges']==0
    assert out['report']['topology_after']['inconsistent_edges']==0
    assert out['report']['acceptance_gate'] is False
    assert out['report']['status']=='COMPILED_UNRIGGED_DIAGNOSTIC'
    np.testing.assert_array_equal(out['body']['positions'][:len(b['positions'])],b['positions'])
    np.testing.assert_array_equal(out['body']['shapes']['vrc.v_aa'][:len(b['positions'])],b['shapes']['vrc.v_aa'])
    assert len(out['sides']['Left']['outer_ring'])!=len(out['sides']['Left']['body_ring'])


@pytest.mark.parametrize('gap,want',[(1e-15,4),(1e-5,6)])
def test_stored_topology_counts_real_saved_seams_without_epsilon_welding(gap,want):
    # Two triangles share their diagonal only when their stored coordinates match.
    p=np.array([[0,0,1],[1,0,1],[1,1,1],[0,0,1+gap],[1,1,1+gap],[0,1,1+gap]],float)
    surface={'positions':p,'faces':np.array([[0,1,2],[3,4,5]])}
    assert stage().topology(surface,coordinate_encoding='STORED_FLOAT32')['boundary_edges']==want
    assert stage().topology(surface)['boundary_edges']==6  # Legacy report semantics retained.
    np.testing.assert_array_equal(surface['positions'],p)


def test_source_band_stored_topology_is_explicit_and_preserves_geometry():
    _,f,b,d,s=sample()
    legacy=stage().compile_source_band(b,f,d,s)
    stored=stage().compile_source_band(b,f,d,s,topology_coordinates='STORED_FLOAT32')
    assert stored['report']['topology_coordinate_encoding']=='STORED_FLOAT32'
    assert stored['report']['topology_after']['boundary_edges']==0
    assert 'topology_coordinate_encoding' not in legacy['report']
    for key in ('positions','normals','uv','faces'):
        np.testing.assert_array_equal(stored['body'][key],legacy['body'][key])


def test_relocated_source_band_keeps_held_end_plane_and_distal_source_rows():
    _,f,b,d,s=sample()
    for side in s.values():
        side['origin'][2]=-.02
        side['donor_station_offset']=.03
        side['transition_subdivision']=dict(mode='SOURCE_END_PLANE_RELOCATED',baseline_length=.006,end_station=.03)
    out=stage().compile_source_band(b,f,d,s,topology_coordinates='STORED_FLOAT32')
    assert out['report']['topology_after']['boundary_edges']==0
    for side,row in out['sides'].items():
        record=row['station_subdivision']
        assert record['station']==.03
        assert record['parameter_mode']=='SOURCE_END_PLANE_RELOCATED'
        assert row['source_band']['distal_positions_exact']
        offset=row['donor_vertex_offset']
        for entry in record['new_vertices']:
            assert abs(out['body']['positions'][offset+entry['vertex'],2]-.01)<1e-14


@pytest.mark.parametrize('end',[0,.006,.01,.051,float('nan'),float('inf'),True])
def test_relocated_source_band_refuses_unbounded_or_nonfinite_station(end):
    option=dict(mode='SOURCE_END_PLANE_RELOCATED',baseline_length=.006,end_station=end)
    with pytest.raises(stage().Refused):stage().validate_end_plane_option(option,end)


@pytest.mark.parametrize('kind',['overlap','reflection','offset','axis','extra','missing'])
def test_invalid_scope_or_placement_refuses(kind):
    _,f,b,d,s=sample()
    if kind=='overlap':s['Right']['body_original_face_ids']=s['Left']['body_original_face_ids']
    if kind=='reflection':s['Right']['reflection']=False
    if kind=='offset':s['Left']['donor_station_offset']=-.1
    if kind=='axis':s['Left']['width_axis']=[0,0,1]
    if kind=='extra':s['Tail']=copy.deepcopy(s['Left'])
    if kind=='missing':del s['Right']
    with pytest.raises((stage().Refused,ValueError)):stage().compile_hands(b,f,d,s)


def test_boundary_seam_duplicates_are_geometric_only_and_no_attribute_welding():
    a,f=tube();b={'positions':a['POSITION'],'normals':a['NORMAL'],'uv':a['TEXCOORD_0'],'faces':f,
      'materials':np.zeros(len(f),int),'source_face':np.arange(len(f)),'shapes':{}}
    cut=stage().cut_surface(b,np.arange(len(f)),[0,0,0],[0,0,1],keep_positive=False)['surface']
    rings=stage().plane_boundaries(cut,[0,0,0],[0,0,1])
    assert len(rings)==1 and len(rings[0])>=8
    np.testing.assert_array_equal(cut['uv'][:len(a['POSITION'])],a['TEXCOORD_0'])


def test_cap_refuses_a_self_crossing_loop():
    p=np.array([[0,0,0],[1,1,0],[0,1,0],[1,0,0]],float)
    with pytest.raises(stage().Refused):stage().cap(p,[0,1,2,3],[0,0,1],[1,0,0])


def test_matching_stage_input_uses_full_arrays_not_counts():
    _,_,b,_,_=sample();other=copy.deepcopy(b)
    stage().verify_input(b,other)
    other['shapes']['vrc.v_aa'][0,0]+=.01
    with pytest.raises(stage().Refused,match='shape'):stage().verify_input(b,other)


def test_source_band_retains_existing_uvs_and_distal_geometry():
    _,f,b,d,s=sample();out=stage().compile_source_band(b,f,d,s)
    assert out['report']['topology_after']['boundary_edges']==0
    assert out['report']['topology_after']['overused_edges']==0
    assert out['report']['topology_after']['inconsistent_edges']==0
    assert np.all(out['body']['materials']>=0)
    for side,row in out['sides'].items():
        assert row['source_band']['moved_vertices']>0
        assert row['source_band']['distal_positions_exact']
        assert row['source_band']['original_uv_rows_exact']
    np.testing.assert_array_equal(out['body']['shapes']['vrc.v_aa'][:len(b['positions'])],b['shapes']['vrc.v_aa'])


def test_boundary_edge_split_preserves_shape_and_uv_interpolation():
    a,f,b,_,_=sample();cut=stage().cut_surface(b,np.arange(len(f)//2),[0,0,0],[0,0,1],keep_positive=False)['surface']
    loop=stage().plane_boundaries(cut,[0,0,0],[0,0,1])[0];x,y=loop[:2];point=.25*cut['positions'][x]+.75*cut['positions'][y]
    out,rows=stage().split_boundary(cut,[{'edge':[x,y],'t':.75,'position':point.tolist()}])
    assert len(rows)==1
    new=rows[0]['vertex']
    np.testing.assert_array_equal(out['uv'][new],.25*cut['uv'][x]+.75*cut['uv'][y])
    np.testing.assert_array_equal(out['shapes']['vrc.v_aa'][new],.25*cut['shapes']['vrc.v_aa'][x]+.75*cut['shapes']['vrc.v_aa'][y])
    assert stage().topology(out)['overused_edges']==0


def test_source_band_refuses_nonpositive_band_or_wrong_hidden_material():
    _,f,b,d,s=sample();s['Left']['donor_station_offset']=0
    with pytest.raises(stage().Refused):stage().compile_source_band(b,f,d,s)


def test_welded_shape_deltas_match_even_if_existing_key_reaches_the_wrist():
    _,f,b,d,s=sample();out=stage().compile_source_band(b,f,d,s)['body']
    used=np.unique(out['faces']);p=out['positions'][used];delta=out['shapes']['vrc.v_aa'][used]
    _,inv=np.unique(p,axis=0,return_inverse=True)
    for label in range(inv.max()+1):
        at=np.flatnonzero(inv==label)
        assert np.max(np.abs(delta[at]-delta[at[0]]))<1e-12


def test_same_count_new_defect_cannot_replace_an_old_defect():
    a,f=tube();surface={'positions':a['POSITION'],'faces':f[:-1]}
    other={'positions':a['POSITION'].copy(),'faces':f[:-1].copy()};other['positions']+=3
    assert stage().topology(surface)==stage().topology(other)
    with pytest.raises(stage().Refused,match='new boundary'):stage().assert_no_new_defects(surface,other)


def test_inherited_defect_multiplicity_cannot_worsen_while_counts_stay_equal():
    p=np.array([[0,0,0],[1,0,0],[0,1,0],[0,0,1]],float)
    f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]],np.int64)
    before={'positions':p,'faces':np.repeat(f,3,axis=0)}
    after={'positions':p,'faces':np.repeat(f,[4,2,3,3],axis=0)}
    assert stage().topology(before)==stage().topology(after)
    with pytest.raises(stage().Refused,match='worsened'):stage().assert_no_new_defects(before,after)


def test_repair_primitive_mapping_retains_new_source_atlas_faces():
    arrays={'POSITION':np.zeros((6,3)),'NORMAL':np.tile([0.,0.,1.],(6,1)),'TEXCOORD_0':np.zeros((6,2))}
    prims=[np.array([[0,1,2]]),np.array([[3,4,5]])]
    report={'retained_original_face_ids_in_output_order':[1],'removed_original_faces':[0], 'output_triangles':2,
            'patches':[{'material_source':'SOURCE_ATLAS','replacement_triangles':1}]}
    donor=stage().donor_inventory(arrays,prims,report)
    assert donor['source_face'].tolist()==[1,-1]
    assert donor['materials'].tolist()==[5,6]
    assert len(donor['faces'])==2


@pytest.mark.parametrize('kind',['drop','extra','wrong_material','count','duplicate_ids'])
def test_repair_inventory_cannot_silently_drop_a_primitive(kind):
    arrays={'POSITION':np.zeros((6,3)),'NORMAL':np.tile([0.,0.,1.],(6,1)),'TEXCOORD_0':np.zeros((6,2))}
    prims=[np.array([[0,1,2]]),np.array([[3,4,5]])]
    r={'retained_original_face_ids_in_output_order':[1],'removed_original_faces':[0],'output_triangles':2,
       'patches':[{'material_source':'SOURCE_ATLAS','replacement_triangles':1}]}
    if kind=='drop':prims=prims[:1]
    if kind=='extra':prims.append(prims[1])
    if kind=='wrong_material':r['patches'][0]['material_source']='REMESH_UNVERIFIED'
    if kind=='count':r['output_triangles']=3
    if kind=='duplicate_ids':r['retained_original_face_ids_in_output_order']=[1,1]
    with pytest.raises(stage().Refused):stage().donor_inventory(arrays,prims,r)


def test_compact_output_preserves_every_corner_and_shape_with_explicit_maps():
    _,_,body,_,_=sample();body['faces']=body['faces'][12:];body['materials']=body['materials'][12:];body['source_face']=body['source_face'][12:]
    result={'body':body,'sides':{'Left':{'inner_ring':[0,1]}},'patches':[],'report':{}}
    before=copy.deepcopy(result);out,mapping=stage().compact_output(body);used=np.unique(body['faces'])
    assert mapping['new_to_old']==used.tolist()
    assert mapping['old_to_new']==[int(np.flatnonzero(used==i)[0]) if i in used else -1 for i in range(len(body['positions']))]
    for k in ('positions','normals','uv'):
        assert np.array_equal(out[k][out['faces']],body[k][body['faces']])
        assert np.array_equal(result['body'][k],before['body'][k])
    for k in body['shapes']:
        assert np.array_equal(out['shapes'][k][out['faces']],body['shapes'][k][body['faces']])
    assert result['sides']==before['sides']
    assert mapping['provenance_vertex_space']=='PRECOMPACTION_RENDER_VERTEX_IDS'


@pytest.mark.parametrize('bad',['faces','normals','shape'])
def test_compaction_refuses_invalid_attribute_or_face_rows(bad):
    _,_,body,_,_=sample()
    if bad=='faces':body['faces'][0,0]=-1
    if bad=='normals':body['normals']=body['normals'][:-1]
    if bad=='shape':body['shapes']['vrc.v_aa'][0,0]=np.nan
    with pytest.raises(stage().Refused):stage().compact_output(body)


def stored_sample():
    _,_,data,_,_=sample();n=len(data['positions'])
    def convert(x):return np.c_[x[:,0],-x[:,2],x[:,1]].astype(np.float32)
    norm=convert(data['normals']).astype(float);norm=(norm/np.linalg.norm(norm,axis=1)[:,None]).astype(np.float32)
    uv=data['uv'].copy();uv[:,1]=1-uv[:,1]
    actual={'positions':convert(data['positions']),'faces':data['faces'].copy(),
            'uv':uv.astype(np.float32)[data['faces']].reshape(-1,2),
            'normals':norm,'corner_normals':norm[data['faces']].reshape(-1,3),
            'materials':data['materials'].copy(),'matrix':np.eye(4),
            'normal_storage':{'name':'custom_normal','domain':'POINT','type':'FLOAT_VECTOR','length':n},
            'uv_names':['UVMap'],'uv_active':'UVMap','uv_render':['UVMap'],
            'shape_coordinates':{'Basis':convert(data['positions']),**{k:convert(data['positions']+d) for k,d in data['shapes'].items()}}}
    return data,actual


def test_storage_guard_checks_actual_full_arrays_in_blender_coordinate_frame():
    data,actual=stored_sample();assert stage().verify_stored_arrays(data,actual)==0


@pytest.mark.parametrize('bad',['position','face','uv','normal','corner','material','matrix','normal_domain','uv_active','shape','extra_shape'])
def test_storage_guard_refuses_changed_model_storage(bad):
    data,a=stored_sample()
    if bad=='position':a['positions'][0,0]+=.001
    if bad=='face':a['faces'][0]=a['faces'][0,::-1]
    if bad=='uv':a['uv'][0,0]+=.001
    if bad=='normal':a['normals'][0]=[0,1,0]
    if bad=='corner':a['corner_normals'][0]=[0,1,0]
    if bad=='material':a['materials'][0]=7
    if bad=='matrix':a['matrix'][0,3]=1
    if bad=='normal_domain':a['normal_storage']['domain']='CORNER'
    if bad=='uv_active':a['uv_active']='Other'
    if bad=='shape':a['shape_coordinates']['vrc.v_aa'][0,0]+=.001
    if bad=='extra_shape':a['shape_coordinates']['invented']=a['positions']
    with pytest.raises(stage().Refused):stage().verify_stored_arrays(data,a)


def test_source_band_exposes_final_donor_face_and_vertex_mapping_after_second_cut():
    _,f,b,d,s=sample();out=stage().compile_source_band(b,f,d,s)
    for side,row in out['sides'].items():
        mapping=row['donor_mapping'];face_ids=np.array(mapping['final_face_ids'])
        assert np.array_equal(out['body']['faces'][face_ids],np.array(mapping['precompaction_triangles']))
        assert len(mapping['source_target_face_ids'])==len(face_ids)
        assert len(mapping['precompaction_vertex_ids'])==mapping['vertex_count']
        assert mapping['winding_reversed']==(side=='Right')
        assert mapping['matrix_donor_target_to_body_target']==s[side]['matrix']
        assert len(row['source_band']['moved_vertex_ids'])==row['source_band']['moved_vertices']
        assert mapping['transition_modified_precompaction_vertices']==[row['donor_vertex_offset']+v for v in row['source_band']['moved_vertex_ids']]
    for row in out['patches']:
        assert np.all(out['body']['materials'][row['faces']]==7)


def test_output_paths_refuse_existing_staging_or_foreign_receipt(tmp_path):
    root=tmp_path;dest=root/'builds/_work/relay/fresh';job={'staging':str(dest),'receipt':str(dest/'receipt.json')}
    result=stage().output_paths(job,root)
    assert result['candidate']==dest/'hand.blend'
    dest.mkdir(parents=True)
    with pytest.raises(stage().Refused,match='fresh'):stage().output_paths(job,root)
    job['staging']=str(root/'elsewhere');job['receipt']=str(root/'elsewhere/receipt.json')
    with pytest.raises(stage().Refused,match='namespace'):stage().output_paths(job,root)
    job['staging']=str(root/'builds/_work/relay/other')
    with pytest.raises(stage().Refused,match='receipt'):stage().output_paths(job,root)


def test_runtime_refuses_without_inherited_transaction_before_importing_blender(monkeypatch,tmp_path):
    from factory.supervisor import lease
    def deny(stage_id):
        assert stage_id=='relay_hand_integrate'
        raise RuntimeError('missing inherited lease')
    monkeypatch.setattr(lease,'assert_inherited_transaction',deny)
    with pytest.raises(RuntimeError,match='missing inherited lease'):stage().run({},tmp_path/'job.json',repo_root=tmp_path)


def test_key_settings_omit_only_coordinates_and_do_not_mutate_input():
    snapshot={'use_relative':True,'blocks':[{'name':'Basis','coordinates':np.zeros((3,3),np.float32),'slider_min':0.0}]}
    out=stage().key_settings(snapshot)
    assert out=={'use_relative':True,'blocks':[{'name':'Basis','slider_min':0.0}]}
    assert 'coordinates' in snapshot['blocks'][0]


def test_attribute_scope_refuses_losing_unknown_face_masks():
    baseline=[{'name':'position','domain':'POINT','type':'FLOAT_VECTOR'},
              {'name':'UVMap','domain':'CORNER','type':'FLOAT2'},
              {'name':'custom_normal','domain':'POINT','type':'FLOAT_VECTOR'}]
    stage().check_attribute_scope(baseline)
    with pytest.raises(stage().Refused,match='unsupported mesh attribute'):
        stage().check_attribute_scope(baseline+[{'name':'facial_mask','domain':'POINT','type':'FLOAT'}])
    with pytest.raises(stage().Refused):stage().check_attribute_scope([{**baseline[0],'type':'BOOLEAN'}])


def structural_fixture():
    mesh={'positions':np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32),
          'edges':np.array([[0,1],[1,2],[2,0]],np.int64),
          'loop_vertices':np.array([0,1,2],np.int64),'loop_edges':np.array([0,1,2],np.int64),
          'faces':np.array([[0,1,2]],np.int64),'loop_starts':np.array([0],np.int64),
          'loop_totals':np.array([3],np.int64)}
    attrs={'position':mesh['positions'].copy(),'.edge_verts':mesh['edges'].copy(),
           '.corner_vert':mesh['loop_vertices'].copy(),'.corner_edge':mesh['loop_edges'].copy()}
    return mesh,attrs


def test_pinned_blender_int32_2d_structural_attribute_type():
    stage().check_attribute_scope([{'name':'.edge_verts','domain':'EDGE','type':'INT32_2D'}])
    for wrong in [('EDGE','INT32_2'),('POINT','INT32_2D'),('EDGE','FLOAT2')]:
        with pytest.raises(stage().Refused):
            stage().check_attribute_scope([{'name':'.edge_verts','domain':wrong[0],'type':wrong[1]}])
    with pytest.raises(stage().Refused):
        stage().check_attribute_scope([{'name':'.private_mask','domain':'POINT','type':'FLOAT'}])


def test_builtin_structural_arrays_match_public_mesh_views_and_winding():
    mesh,attrs=structural_fixture()
    stage().verify_structural_attributes(attrs,mesh)


@pytest.mark.parametrize('damage',['position','edge_attribute','corner_attribute','edge_corner_attribute',
                                  'missing','wrong_count','edge_link','face_winding','polygon_start','polygon_total'])
def test_builtin_attribute_or_polygon_correspondence_damage_refuses(damage):
    mesh,attrs=structural_fixture()
    if damage=='position':attrs['position'][0,0]=.1
    elif damage=='edge_attribute':attrs['.edge_verts'][0]=[1,2]
    elif damage=='corner_attribute':attrs['.corner_vert'][0]=2
    elif damage=='edge_corner_attribute':attrs['.corner_edge'][0]=2
    elif damage=='missing':attrs.pop('.edge_verts')
    elif damage=='wrong_count':attrs['.corner_vert']=attrs['.corner_vert'][:-1]
    elif damage=='edge_link':
        mesh['loop_edges'][0]=1;attrs['.corner_edge'][0]=1
    elif damage=='face_winding':mesh['faces'][0]=[0,2,1]
    elif damage=='polygon_start':mesh['loop_starts'][0]=1
    elif damage=='polygon_total':mesh['loop_totals'][0]=2
    with pytest.raises(stage().Refused):stage().verify_structural_attributes(attrs,mesh)


def test_source_band_analytic_jacobian_matches_independent_local_formula():
    # On these square sides the warp is (x+w, y+w*y/x, z), w=smoothstep(1-z).
    body=np.array([[-2.,-2,0],[2,-2,0],[2,2,0],[-2,2,0]])
    donor=body*.5
    args=(body,[0,1,2,3],donor,[0,1,2,3],np.zeros(3),np.zeros(3),np.array([0.,0,1]),np.array([1.,0,0]),1.)
    j=stage().source_band_jacobian(np.array([.5,.2,.5]),*args)
    np.testing.assert_allclose(j,[[1,0,-1.5],[-.4,2,-.6],[0,0,1]],rtol=0,atol=2e-14)


def test_source_band_analytic_jacobian_defines_symmetric_contour_corner():
    body=np.array([[-2.,-2,0],[2,-2,0],[2,2,0],[-2,2,0]])
    donor=body*.5
    args=(body,[0,1,2,3],donor,[0,1,2,3],np.zeros(3),np.zeros(3),np.array([0.,0,1]),np.array([1.,0,0]),1.)
    j=stage().source_band_jacobian(np.array([.5,.5,.5]),*args)
    # Mean of one-sided x-wall and y-wall derivatives at their common corner.
    np.testing.assert_allclose(j,[[1.5,-.5,-1.5],[-.5,1.5,-1.5],[0,0,1]],rtol=0,atol=2e-14)


@pytest.mark.parametrize('q',[[0.,0,.5],[.5,.2,float('nan')]])
def test_source_band_jacobian_refuses_undefined_or_nonfinite_input(q):
    body=np.array([[-2.,-2,0],[2,-2,0],[2,2,0],[-2,2,0]])
    args=(body,[0,1,2,3],body*.5,[0,1,2,3],np.zeros(3),np.zeros(3),np.array([0.,0,1]),np.array([1.,0,0]),1.)
    with pytest.raises(stage().Refused):stage().source_band_jacobian(np.array(q),*args)


def test_compiler_uses_analytic_normals_for_an_interior_wrist_band_point():
    a,f=tube(n=4);b,g=tube(n=4,shift=4.)
    attrs={k:np.r_[a[k],b[k]] for k in a};faces=np.r_[f,g+len(a['POSITION'])]
    body={'positions':attrs['POSITION'],'normals':attrs['NORMAL'],'uv':attrs['TEXCOORD_0'],
          'faces':faces,'materials':np.zeros(len(faces),np.int64),'source_face':np.arange(len(faces)),'shapes':{}}
    donor,h=tube(n=4,radius=.6,inner=.35)
    d={'attributes':donor,'faces':h,'materials':np.zeros(len(h),np.int64),'source_face':np.arange(len(h))}
    sides={}
    for side,offset,ids in [('Left',0,list(range(len(f)))),('Right',4,list(range(len(f),len(faces))))]:
        matrix=np.eye(4);matrix[0,3]=offset
        if side=='Right':matrix[0,0]=-1
        sides[side]={'matrix':matrix.tolist(),'reflection':side=='Right','body_original_face_ids':ids,
                    'origin':[offset,0,0],'normal':[0,0,1],'width_axis':[1,0,0],'donor_station_offset':1.}
    result=stage().compile_source_band(body,faces,d,sides)
    # x-facing source row at station .2: radial gain .4 and dw/dz=-.96.
    want=np.array([1.,0,.384]);want/=np.linalg.norm(want)
    row=result['sides']['Left']['donor_vertex_offset']+4
    np.testing.assert_allclose(result['body']['normals'][row],want,rtol=0,atol=5e-15)

def station_surface():
    p=np.array([[0.,0,0],[2,0,0],[0,2,0],[2,2,0],[5,0,0],[6,0,0],[5,1,0]])
    return dict(positions=p,normals=np.tile([0.,0,1],(len(p),1)),uv=p[:,:2]/6,
        faces=np.array([[0,1,2],[1,3,2],[4,5,6]]),materials=np.array([1,1,2]),
        source_face=np.array([10,11,12]),shapes={'AA':p*.01})


def test_source_station_split_preserves_oriented_surface_and_corner_provenance():
    s=station_surface();out,record=stage().split_source_station(s,[0,1],[0,0,0],[1,0,0],1.)
    assert len(out['faces'])==7 and len(record['new_vertices'])==3
    for key in ('positions','normals','uv'):np.testing.assert_array_equal(out[key][:len(s[key])],s[key])
    np.testing.assert_array_equal(out['faces'][-1],s['faces'][-1])
    np.testing.assert_array_equal(out['shapes']['AA'][:len(s['positions'])],s['shapes']['AA'])
    t=out['positions'][out['faces']];cross=np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]);assert np.all(cross[:,2]>0)
    for sid in (10,11):assert np.isclose(cross[out['source_face']==sid,2].sum(),4.)
    for row in record['new_vertices']:
        a,b=row['edge'];t=row['t'];v=row['vertex']
        np.testing.assert_array_equal(out['uv'][v],(1-t)*s['uv'][a]+t*s['uv'][b])
        assert out['positions'][v,0]==1.
    assert record['split_source_face_ids']==[10,11]


def test_source_station_split_preserves_distinct_uv_seams_and_exact_shared_positions():
    s=station_surface();s['positions']=np.r_[s['positions'],s['positions'][[1,2]]]
    s['uv']=np.r_[s['uv'],[[.9,.1],[.9,.8]]];s['normals']=np.r_[s['normals'],np.tile([0,0,1],(2,1))]
    s['shapes']['AA']=np.r_[s['shapes']['AA'],s['shapes']['AA'][[1,2]]];s['faces'][1]=[7,3,8]
    out,_=stage().split_source_station(s,[0,1],[0,0,0],[1,0,0],1.)
    at=np.flatnonzero(np.all(out['positions']==[1,1,0],axis=1))
    assert len(at)==2 and not np.array_equal(out['uv'][at[0]],out['uv'][at[1]])


def test_source_station_split_refuses_incomplete_crossing_edge_scope():
    with pytest.raises(stage().Refused,match='incomplete crossing-edge'):
        stage().split_source_station(station_surface(),[0],[0,0,0],[1,0,0],1.)


def test_source_station_through_existing_corner_has_no_zero_area_children():
    s=station_surface();s['positions'][2,0]=1.
    out,r=stage().split_source_station(s,[0,1],[0,0,0],[1,0,0],1.)
    t=out['positions'][out['faces']]
    assert np.all(np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)>0)
    assert len(r['new_vertices'])==1
    assert len(out['faces'])==4
    np.testing.assert_array_equal(out['faces'][-2:],s['faces'][-2:])


@pytest.mark.parametrize('scope',[[],[0,0],[-1],[10],[.5]])
def test_source_station_requires_unique_existing_face_ids(scope):
    with pytest.raises(stage().Refused):
        stage().split_source_station(station_surface(),scope,[0,0,0],[1,0,0],1.)


def test_end_plane_is_explicit_and_reports_baseline_residuals_without_moving_held_rows():
    h=stage();_,f,b,d,s=sample()
    for side in s:
        s[side]['donor_station_offset']=.01
    old=h.compile_source_band(b,f,d,s)
    assert all('station_subdivision' not in v for v in old['sides'].values())
    for side in s:s[side]['transition_subdivision']=dict(mode='SOURCE_END_PLANE',baseline_length=.006,end_station=.01)
    new=h.compile_source_band(b,f,d,s)
    for side,row in new['sides'].items():
        r=row['station_subdivision'];assert r['mode']=='SOURCE_END_PLANE' and r['station']==.01
        assert r['new_vertices'] and r['no_new_opposed_source_faces']
        assert set(r['orientation']['opposed_source_face_ids'])<=set(r['baseline_orientation']['opposed_source_face_ids'])
        assert r['orientation']['acceptance_gate'] is False
        mapping=row['donor_mapping'];assert mapping['repaired_donor_vertex_count']==len(d['attributes']['POSITION'])
        assert max(x['vertex'] for x in r['new_vertices'])<mapping['vertex_count']
        np.testing.assert_array_equal(new['body']['faces'][mapping['final_face_ids']],mapping['precompaction_triangles'])
        assert set(mapping['source_target_face_ids'])<=set(d['source_face'])
        transformed,_=h.fit.transform_attributes(d['attributes'],d['faces'],s[side]['matrix'],declared_reflection=s[side]['reflection'])
        held=np.flatnonzero((transformed['POSITION']-s[side]['origin'])@h.fit.unit(s[side]['normal'])>=.01)
        for key,attr in [('positions','POSITION'),('normals','NORMAL'),('uv','TEXCOORD_0')]:
            np.testing.assert_array_equal(new['body'][key][row['donor_vertex_offset']+held],transformed[attr][held])
    for key in ('positions','normals','uv'):np.testing.assert_array_equal(new['body'][key][:len(b[key])],b[key])
    assert new['report']['acceptance_gate'] is False


def test_end_plane_station_identity_survives_last_bit_position_roundoff(monkeypatch):
    h=stage();_,f,b,d,s=sample();original=h.split_source_station
    def rounded(*args):
        part,record=original(*args)
        # A plane-derived point can reproject one float64 bit below its station.
        for row in record['new_vertices']:
            i=row['vertex'];part['positions'][i,2]=np.nextafter(part['positions'][i,2],-np.inf)
        return part,record
    monkeypatch.setattr(h,'split_source_station',rounded)
    for side in s:s[side].update(donor_station_offset=.01,transition_subdivision=dict(h.END_PLANE_OPTION))
    result=h.compile_source_band(b,f,d,s)
    for row in result['sides'].values():
        end_ids={r['vertex'] for r in row['station_subdivision']['new_vertices']}
        assert not end_ids.intersection(row['source_band']['moved_vertex_ids'])


@pytest.mark.parametrize('damage',['mode','length','end','baseline','extra','null'])
def test_end_plane_compiler_refuses_unbound_or_inconsistent_options(damage):
    h=stage();_,f,b,d,s=sample();option=dict(mode='SOURCE_END_PLANE',baseline_length=.006,end_station=.01)
    for side in s:s[side]['donor_station_offset']=.01
    if damage=='mode':option['mode']='ANY'
    if damage=='length':s['Left']['donor_station_offset']=.012
    if damage=='end':option['end_station']=.012
    if damage=='baseline':option['baseline_length']=.005
    if damage=='extra':option['relax']=True
    if damage=='null':option=None
    s['Left']['transition_subdivision']=option
    with pytest.raises(h.Refused):h.compile_source_band(b,f,d,s)


def test_new_opposed_source_identity_refuses_even_if_total_count_improves():
    h=stage()
    with pytest.raises(h.Refused,match='new opposed source'):
        h.require_no_new_opposed({'opposed_source_face_ids':[10,11]}, {'opposed_source_face_ids':[12]})
    h.require_no_new_opposed({'opposed_source_face_ids':[10,11]}, {'opposed_source_face_ids':[11]})
