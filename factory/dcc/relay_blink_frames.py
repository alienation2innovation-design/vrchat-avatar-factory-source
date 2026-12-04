"""Pure coordinate bindings for prepared Relay Blink frames, not runtime proof."""
import hashlib
import re

import numpy as np

FRAMES=((25,'AF_Blink_025'),(50,'AF_Blink_050'),(75,'AF_Blink_075'),(100,'Blink'))
NAMES=tuple(name for _,name in FRAMES)


class Refused(RuntimeError):pass


def need(value,message):
    if not value:raise Refused(message)


def has_helpers(names):return any(str(n).startswith('AF_Blink_') for n in names)


def validate(contract):
    need(isinstance(contract,dict) and set(contract)=={'schema','mesh','final_shape','coordinate_encoding','frames','runtime_binding','acceptance_gate'},'exact Blink frame contract required')
    need(contract['schema']=='af-relay-blink-frames/1' and contract['mesh']=='Relay_Body'
         and contract['final_shape']=='Blink' and contract['coordinate_encoding']=='BLENDER_LOCAL_FLOAT32_POSITIONS'
         and contract['runtime_binding']=='NOT_BOUND' and contract['acceptance_gate'] is False,'unsupported Blink frame interpretation')
    rows=contract['frames'];need(isinstance(rows,list) and len(rows)==4,'four explicit Blink frames required')
    for row,(weight,name) in zip(rows,FRAMES):
        need(isinstance(row,dict) and set(row)=={'weight','source_shape','coordinate_sha256'}
             and type(row['weight']) is int and row['weight']==weight and row['source_shape']==name
             and isinstance(row['coordinate_sha256'],str) and re.fullmatch('[0-9a-f]{64}',row['coordinate_sha256']),
             'invalid ordered Blink frame')
    return contract


def coordinate_hash(value):
    a=np.asarray(value,dtype='<f4')
    need(a.ndim==2 and a.shape[1]==3 and len(a)>0 and np.isfinite(a).all(),'finite complete float32 shape coordinates required')
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def bind(coordinates):
    need(isinstance(coordinates,dict) and set(NAMES)<=set(coordinates),'prepared Blink frame absent')
    need({n for n in coordinates if str(n).startswith('AF_Blink_')}==set(NAMES[:-1]),'unknown Blink helper')
    counts={np.asarray(coordinates[n]).shape for n in NAMES}
    need(len(counts)==1,'Blink frame coordinate inventories differ')
    return dict(schema='af-relay-blink-frames/1',mesh='Relay_Body',final_shape='Blink',
        coordinate_encoding='BLENDER_LOCAL_FLOAT32_POSITIONS',
        frames=[dict(weight=w,source_shape=n,coordinate_sha256=coordinate_hash(coordinates[n])) for w,n in FRAMES],
        runtime_binding='NOT_BOUND',acceptance_gate=False)


def verify(contract,coordinates):
    validate(contract);need(bind(coordinates)==contract,'Blink source coordinate hash differs');return contract


def rebind(source_contract,report_pin,pointer,source_coordinates,output_coordinates):
    if source_contract is None:
        need(not has_helpers(source_coordinates) and not has_helpers(output_coordinates),'Blink helpers lack a bound source contract')
        return {}
    verify(source_contract,source_coordinates)
    need(isinstance(report_pin,dict) and set(report_pin)=={'path','sha256'} and isinstance(report_pin['path'],str)
         and report_pin['path'] and isinstance(report_pin['sha256'],str) and re.fullmatch('[0-9a-f]{64}',report_pin['sha256'])
         and pointer in ('/construction/blink_frame_contract','/blink_frame_contract'),'exact source Blink report binding required')
    return {'blink_frame_contract':bind(output_coordinates),
            'blink_frame_source':{'report':dict(report_pin),'json_pointer':pointer}}
