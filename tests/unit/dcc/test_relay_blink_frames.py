"""Exact frame-coordinate bindings, without a simulated application pass."""
import copy
import importlib
import numpy as np
import pytest


def module():return importlib.import_module('factory.dcc.relay_blink_frames')


def coordinates():
    base=np.array([[0.,0,0],[1,0,0],[0,1,0]],np.float32)
    return {name:base+[0,0,value] for name,value in [('Basis',0),('AF_Blink_025',.025),('AF_Blink_050',.05),('AF_Blink_075',.075),('Blink',.1)]}


def test_bind_and_rebind_compacted_appended_coordinates():
    m=module();src=coordinates();old=m.bind(src)
    out={k:np.r_[v[[2,0,1]],[[3,4,5]]] for k,v in src.items()}
    fields=m.rebind(old,{'path':'face-report.json','sha256':'a'*64},'/construction/blink_frame_contract',src,out)
    assert fields['blink_frame_contract']==m.bind(out)
    assert fields['blink_frame_contract']!=old
    assert fields['blink_frame_source']=={'report':{'path':'face-report.json','sha256':'a'*64},'json_pointer':'/construction/blink_frame_contract'}
    assert old['runtime_binding']=='NOT_BOUND' and old['acceptance_gate'] is False
    assert m.verify(old,src)==old


@pytest.mark.parametrize('damage',['hash','weight','name','mesh','encoding','runtime','acceptance','extra','duplicate'])
def test_false_or_ambiguous_contract_refuses(damage):
    m=module();coords=coordinates();c=m.bind(coords)
    if damage=='hash':c['frames'][0]['coordinate_sha256']='0'*64
    elif damage=='weight':c['frames'][0]['weight']=True
    elif damage=='name':c['frames'][0]['source_shape']='Blink'
    elif damage=='mesh':c['mesh']='Other'
    elif damage=='encoding':c['coordinate_encoding']='UNITY_VERTICES'
    elif damage=='runtime':c['runtime_binding']='READY'
    elif damage=='acceptance':c['acceptance_gate']=True
    elif damage=='extra':c['safe']=True
    else:c['frames'][1]=copy.deepcopy(c['frames'][0])
    with pytest.raises(m.Refused):m.verify(c,coords)


@pytest.mark.parametrize('damage',['missing','unknown','nonfinite','count','no_parent','source_change'])
def test_incomplete_frame_arrays_never_get_implicit_authority(damage):
    m=module();coords=coordinates();c=m.bind(coords);other=copy.deepcopy(coords)
    if damage=='missing':other.pop('AF_Blink_050')
    elif damage=='unknown':other['AF_Blink_999']=other['Blink']
    elif damage=='nonfinite':other['Blink'][0,0]=np.inf
    elif damage=='count':other['Blink']=other['Blink'][:2]
    elif damage=='no_parent':c=None
    else:coords['Blink'][0,0]+=.01
    with pytest.raises(m.Refused):m.rebind(c,{'path':'x.json','sha256':'a'*64},'/blink_frame_contract',coords,other)


def test_legacy_shapes_without_helpers_do_not_gain_a_contract():
    m=module();c={'Basis':np.zeros((3,3)),'Blink':np.ones((3,3))}
    assert m.rebind(None,{'path':'x','sha256':'a'*64},'/blink_frame_contract',c,c)=={}
