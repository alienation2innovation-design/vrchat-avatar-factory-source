"""Host integration controls, not a rendered or runtime lid acceptance."""
import copy

import numpy as np
import pytest

from tests.unit.avatar.test_relay_face_prepare import frame_fixture,stage


@pytest.mark.parametrize('settings',[None,False,{}, {'schema':'af-relay-lid-transition/0'}])
def test_explicit_transition_option_cannot_be_silently_ignored(settings):
    m=stage();target,p=frame_fixture();p['lid_transition']=settings
    with pytest.raises(m.Refused,match='transition'):m.compile_face(target,p)


@pytest.fixture(scope='module')
def baseline():
    m=stage();target,p=frame_fixture();p['source_normal_policy']='EXACT_POSITION_AREA_WEIGHTED'
    old=m.compile_face(target,p)
    cores={side:m.compile_lid_panels(target,e) for side,e in p['eyes'].items()}
    for side,core in cores.items():
        row=old['report']['lid_margin_checks'][side]
        core.update(vertex_start=row['body_vertex_start'],face_start=row['body_face_start'])
    return target,p,old,cores


def fixture_transition(target,eye,core,normals,settings):
    """Synthetic routing fixture; source partition/motion belongs to API tests."""
    from blender_scripts.authoring import relay_lid_transition as T
    assert settings==T.SETTINGS
    eye_face=min(eye['target_face_ids']);body_face=eye_face-32
    def piece(ids):
        addresses=[dict(target_face=fi,barycentric=bc.tolist()) for fi in ids for bc in np.eye(3)]
        fields=T.interpolate_fields(target,addresses,dict(positions=target['positions'],uv=target['uv'],normals=normals))
        return dict(**fields,faces=np.arange(len(addresses)).reshape(-1,3),vertex_source=addresses,
                    triangle_source=np.array(ids),materials=np.zeros(len(ids),int))
    collar=piece([eye_face]);v=collar['positions'];frames={0:v.copy()}
    for weight in (25,50,75,100):
        frame=v.copy();frame[1:,2]+=weight*1e-6;frames[weight]=frame
    collar.update(frames=frames,stationary_outer_vertex_ids=np.array([0]),
        source_face_replacements=[body_face,eye_face],triangle_source=[{'target_face':eye_face}],
        residuals={'BODY':piece([body_face,eye_face]),'EYE':piece([eye_face])},
        report={'fixture_only':True,'acceptance_gate':False})
    return collar


def integrated_fixture(monkeypatch,baseline):
    from blender_scripts.authoring import relay_lid_transition as T
    target,p,old,cores=copy.deepcopy(baseline);p['lid_transition']=dict(T.SETTINGS)
    # A future source field must be carried without a name allowlist. Nonzero
    # eye-area values also prevent all-zero interpolation from passing by luck.
    v=old['body']['positions'];old['body']['shapes']['future_field']=v*np.array([.01,.02,.03])
    old['body']['shapes']['LookUp']=v*np.array([.003,.002,.001])
    before=copy.deepcopy(old);monkeypatch.setattr(T,'compile_transition',fixture_transition)
    stage()._apply_lid_transition(target,p,old,cores)
    return target,p,before,old


def test_integration_preserves_existing_rows_and_all_shape_fields(monkeypatch,baseline):
    from blender_scripts.authoring import relay_lid_transition as T
    target,p,old,new=integrated_fixture(monkeypatch,baseline);n=len(old['body']['positions'])
    for key in ('positions','uv','normals'):assert np.array_equal(new['body'][key][:n],old['body'][key])
    assert set(new['body']['shapes'])==set(old['body']['shapes'])
    for name,delta in old['body']['shapes'].items():assert np.array_equal(new['body']['shapes'][name][:n],delta)
    inherited={name:delta[:len(target['positions'])] for name,delta in old['body']['shapes'].items()}
    for side,row in new['report']['lid_transition']['sides'].items():
        for owner,mesh in (('BODY',new['body']),('EYE',new['eyes'][side])):
            piece=row['residuals'][owner];start=piece['vertex_start'];end=start+piece['vertex_count']
            for name,value in T.interpolate_fields(target,piece['vertex_source'],inherited).items():
                assert np.array_equal(mesh['shapes'][name][start:end],value)
            assert np.all(mesh['materials'][piece['face_start']:piece['face_start']+piece['face_count']]==0)
        previous=old['eyes'][side];eye=new['eyes'][side];ne=len(previous['positions'])
        for key in ('positions','uv','normals'):assert np.array_equal(eye[key][:ne],previous[key])
        assert all(np.count_nonzero(delta[:ne])==0 for delta in eye['shapes'].values())
        collar=row['collar'];start=collar['vertex_start'];end=start+collar['vertex_count']
        for weight,name in ((25,'AF_Blink_025'),(50,'AF_Blink_050'),(75,'AF_Blink_075'),(100,'Blink')):
            expected=np.array([[0.,0,0],[0,0,weight*1e-6],[0,0,weight*1e-6]])
            assert np.allclose(new['body']['shapes'][name][start:end],expected,atol=1e-16,rtol=0)
        for name,value in T.interpolate_fields(target,collar['vertex_source'],inherited).items():
            if name in ('Blink','AF_Blink_025','AF_Blink_050','AF_Blink_075'):continue
            assert np.array_equal(new['body']['shapes'][name][start:end],value)


def test_replacements_remove_both_original_owners_and_refresh_bindings(monkeypatch,baseline):
    m=stage();target,p,old,new=integrated_fixture(monkeypatch,baseline)
    rows=new['report']['lid_transition']['sides'];removed={i for row in rows.values() for i in row['source_face_replacements']}
    keep=~np.isin(old['body']['source_face'],list(removed));count=int(keep.sum())
    assert np.array_equal(new['body']['faces'][:count],old['body']['faces'][keep])
    assert np.array_equal(new['body']['materials'][:count],old['body']['materials'][keep])
    for side,e in old['eyes'].items():
        source=np.r_[sorted(p['eyes'][side]['target_face_ids']),np.full(len(e['faces'])-len(p['eyes'][side]['target_face_ids']),-1)]
        mask=~np.isin(source,rows[side]['source_face_replacements'])
        assert np.array_equal(new['eyes'][side]['faces'][:mask.sum()],e['faces'][mask])
        assert np.array_equal(new['eyes'][side]['materials'][:mask.sum()],e['materials'][mask])
        check=new['report']['lid_margin_checks'][side];oldcheck=old['report']['lid_margin_checks'][side]
        oldstart=oldcheck['body_face_start'];amount=oldcheck['added_triangles']
        assert np.array_equal(new['body']['faces'][check['body_face_ids']],old['body']['faces'][oldstart:oldstart+amount])
    report=new['report'];assert report['body_triangles']==len(new['body']['faces'])
    assert report['eye_triangles']=={s:len(e['faces']) for s,e in new['eyes'].items()}
    assert report['lid_transition']['acceptance_gate'] is False
    assert any('gaps' in text for text in report['lid_transition']['limitations'])
    for row in report['blink_frame_contract']['frames']:
        b=new['body'];expected=m.importer.array_hash(m.importer.convert_positions(b['positions']+b['shapes'][row['source_shape']]))
        assert row['coordinate_sha256']==expected
    assert report['blink_frame_contract']!=old['report']['blink_frame_contract']


def test_preservation_report_hashes_actual_stored_prefixes(monkeypatch,baseline):
    m=stage();_,_,old,new=integrated_fixture(monkeypatch,baseline);before=old['body']
    row=new['report']['lid_transition']
    expected={'positions':m.importer.array_hash(m.importer.convert_positions(before['positions'])),
              'normals':m.importer.array_hash(m.point_normal_values(before['normals'])),
              'uv':m.importer.array_hash(m.importer.convert_uv(before['uv']))}
    assert row['original_body_stored_prefix_sha256']==expected
    for name,delta in before['shapes'].items():
        assert row['original_stored_shape_prefix_sha256'][name]==m.importer.array_hash(m.importer.convert_positions(before['positions']+delta))


def test_barycentric_report_rounding_never_changes_geometry(monkeypatch,baseline):
    from blender_scripts.authoring import relay_lid_transition as T
    m=stage();target,p,old,cores=copy.deepcopy(baseline);p['lid_transition']=dict(T.SETTINGS)
    exact=np.array([.123456789123,.234567891234,.641975319643])
    def addressed(target,eye,core,normals,settings):
        out=fixture_transition(target,eye,core,normals,settings)
        address=out['vertex_source'][0];address['barycentric']=exact.tolist();tri=target['indices'][address['target_face']]
        out['positions'][0]=exact@target['positions'][tri];out['uv'][0]=exact@target['uv'][tri]
        for frame in out['frames'].values():frame[0]=out['positions'][0]
        return out
    monkeypatch.setattr(T,'compile_transition',addressed);m._apply_lid_transition(target,p,old,cores)
    for row in old['report']['lid_transition']['sides'].values():
        collar=row['collar'];address=collar['vertex_source'][0];tri=target['indices'][address['target_face']]
        actual=old['body']['positions'][collar['vertex_start']]
        assert address['barycentric']==np.round(exact,9).tolist()
        assert np.array_equal(actual,exact@target['positions'][tri])
        assert not np.array_equal(actual,np.asarray(address['barycentric'])@target['positions'][tri])


def test_compile_face_optin_calls_transition_with_current_source_normal_policy(monkeypatch,baseline):
    from blender_scripts.authoring import relay_lid_transition as T
    m=stage();target,p,old,_=copy.deepcopy(baseline);observed=[]
    target['normals'][:]=[.2,0,.98]
    expected=m.continuous_source_normals(target['positions'],target['indices'],target['normals'])
    def compile_checked(target,eye,core,normals,settings):
        assert np.array_equal(normals,expected);observed.append(eye['center'])
        return fixture_transition(target,eye,core,normals,settings)
    monkeypatch.setattr(T,'compile_transition',compile_checked)
    legacy=m.compile_face(target,p)
    assert not observed and 'lid_transition' not in legacy['report']
    for key in ('positions','normals','uv','faces','materials','source_face'):assert np.array_equal(legacy['body'][key],old['body'][key])
    p['lid_transition']=dict(T.SETTINGS);new=m.compile_face(target,p)
    assert len(observed)==2 and 'lid_transition' in new['report']


@pytest.mark.parametrize('damage',['overlap','mouth','wrong_owner','source_uv','missing_source','missing_frame','material','triangle_provenance'])
def test_transition_integration_refuses_mismatched_api_output(monkeypatch,baseline,damage):
    from blender_scripts.authoring import relay_lid_transition as T
    m=stage();target,p,old,cores=copy.deepcopy(baseline);p['lid_transition']=dict(T.SETTINGS)
    first=min(p['eyes']['right']['target_face_ids'])
    def broken(target,eye,core,normals,settings):
        out=fixture_transition(target,eye,core,normals,settings)
        if damage=='overlap':out['source_face_replacements'].append(first)
        if damage=='mouth':out['source_face_replacements'].append(p['mouth']['cut_segments'][0]['face'])
        if damage=='wrong_owner':out['residuals']['EYE']['triangle_source'][0]=out['source_face_replacements'][0]
        if damage=='source_uv':out['uv'][0,0]+=.1
        if damage=='missing_source':out['source_face_replacements'].pop()
        if damage=='missing_frame':out['frames'].pop(50)
        if damage=='material':out['residuals']['BODY']['materials'][0]=4
        if damage=='triangle_provenance':out['residuals']['BODY']['triangle_source'][0]=out['source_face_replacements'][1]
        return out
    monkeypatch.setattr(T,'compile_transition',broken)
    with pytest.raises(m.Refused):m._apply_lid_transition(target,p,old,cores)


@pytest.mark.parametrize('damage',['settings','no_core','no_frames'])
def test_optin_requires_exact_settings_and_bilateral_frame_cores(baseline,damage):
    from blender_scripts.authoring import relay_lid_transition as T
    m=stage();target,p,_,_=copy.deepcopy(baseline);p['lid_transition']=dict(T.SETTINGS)
    if damage=='settings':p['lid_transition']['maximum_lift']=.004
    if damage=='no_core':p['eyes']['left'].pop('functional_lids')
    if damage=='no_frames':p['eyes']['left']['functional_lids'].pop('trajectory')
    with pytest.raises(m.Refused,match='transition'):m.compile_face(target,p)


@pytest.mark.parametrize('field',['uv','normals','materials'])
def test_transition_refuses_eye_front_that_no_longer_matches_source(monkeypatch,baseline,field):
    from blender_scripts.authoring import relay_lid_transition as T
    m=stage();target,p,old,cores=copy.deepcopy(baseline);p['lid_transition']=dict(T.SETTINGS)
    eye=old['eyes']['right'];vertex=eye['faces'][0,0]
    if field=='materials':eye['materials'][0]=4
    else:eye[field][vertex,0]+=.1
    monkeypatch.setattr(T,'compile_transition',fixture_transition)
    with pytest.raises(m.Refused,match='eye front source'):m._apply_lid_transition(target,p,old,cores)
