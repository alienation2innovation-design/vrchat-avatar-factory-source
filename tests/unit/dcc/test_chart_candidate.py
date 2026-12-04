"""Fresh derivative I/O must preserve source bytes, not trust proposal labels."""
import copy
import importlib
import json
import struct

import numpy as np
import pytest

from factory.dcc.model import DccContractError


def api():
    return importlib.import_module('factory.dcc.chart_candidate')


def container(doc, binary):
    raw = json.dumps(doc).encode()
    raw += b' ' * (-len(raw) % 4)
    binary += b'\0' * (-len(binary) % 4)
    return (struct.pack('<III', 0x46546c67, 2, 28+len(raw)+len(binary))
            + struct.pack('<II', len(raw), 0x4e4f534a)+raw
            + struct.pack('<II', len(binary), 0x004e4942)+binary)


def source_file(tmp_path):
    arrays = [np.array([[0,0,0],[1,0,0],[1,1,0],[0,1,0],[.5,.5,0]],dtype='<f4'),
              np.tile(np.array([[0,0,1]],dtype='<f4'),(5,1)),
              np.array([[0,0],[1,0],[1,1],[0,1],[.5,.5]],dtype='<f4'),
              np.array([[0,1,4],[1,2,4],[2,3,4],[3,0,4]],dtype='<u4')]
    doc = dict(asset={'version':'2.0'}, scene=0,scenes=[{'nodes':[0]}],nodes=[{'mesh':0}],
               meshes=[{'primitives':[{'attributes':{'POSITION':0,'NORMAL':1,'TEXCOORD_0':2},'indices':3,'material':0}]}],
               accessors=[],bufferViews=[],buffers=[],materials=[{'normalTexture':{'index':0}}],
               images=[{'bufferView':4,'mimeType':'image/png'}],textures=[{'source':0}])
    data=b''
    for i,(a,typ) in enumerate(zip(arrays,['VEC3','VEC3','VEC2','SCALAR'])):
        doc['bufferViews'].append(dict(buffer=0,byteOffset=len(data),byteLength=a.nbytes))
        doc['accessors'].append(dict(bufferView=i,componentType=5125 if i==3 else 5126,
                                     count=a.size if i==3 else len(a),type=typ))
        data+=a.tobytes()
    texture=b'original-image-bytes'
    doc['bufferViews'].append(dict(buffer=0,byteOffset=len(data),byteLength=len(texture)))
    data+=texture
    doc['buffers']=[{'byteLength':len(data)}]
    path=tmp_path/'source.glb'; path.write_bytes(container(doc,data))
    return path,doc,data,arrays[3]


def test_append_only_derivative_preserves_all_source_bytes(tmp_path):
    m=api(); source,doc,data,faces=source_file(tmp_path)
    out=tmp_path/'candidate.glb'
    chosen=np.array([[0,1,2],[0,2,3]],dtype=np.int64)
    m.write_indices(source,out,chosen)
    before,after,positions,uv=m.inspect_pair(source,out)
    assert np.array_equal(before,faces)
    assert np.array_equal(after,chosen)
    assert positions.shape==(5,3) and uv.shape==(5,2)
    assert data in out.read_bytes()


@pytest.mark.parametrize('change',['image','material','position','bool_index'])
def test_proposal_cannot_change_surface_attributes_or_materials(tmp_path,change):
    m=api(); source,doc,data,faces=source_file(tmp_path)
    out=tmp_path/'candidate.glb'; m.write_indices(source,out,faces)
    from factory.dcc.gltf import _read_container
    changed,binary=_read_container(out)
    if change=='material': changed['materials'][0]['doubleSided']=True
    elif change=='bool_index': changed['nodes'][0]['mesh']=False
    elif change=='image': binary=binary.replace(b'original-image-bytes',b'tampered-image-data!')
    else: binary=struct.pack('<f',.25)+binary[4:]
    out.write_bytes(container(changed,binary))
    with pytest.raises(DccContractError): m.inspect_pair(source,out)


def test_writer_never_overwrites_source_or_existing_candidate(tmp_path):
    m=api(); source,_,_,faces=source_file(tmp_path)
    original=source.read_bytes()
    with pytest.raises((DccContractError,FileExistsError)):m.write_indices(source,source,faces)
    out=tmp_path/'candidate.glb'; out.write_bytes(b'existing')
    with pytest.raises((DccContractError,FileExistsError)):m.write_indices(source,out,faces)
    assert source.read_bytes()==original and out.read_bytes()==b'existing'


@pytest.mark.parametrize('indices',[[[0,1,99]],[[0,1,1]],[[0.,1.,2.]],[]])
def test_malformed_selection_creates_no_file(tmp_path,indices):
    m=api(); source,_,_,_=source_file(tmp_path)
    out=tmp_path/'candidate.glb'
    with pytest.raises(DccContractError):m.write_indices(source,out,np.asarray(indices))
    assert not out.exists()
