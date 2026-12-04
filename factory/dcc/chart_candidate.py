"""Append-only GLB I/O for a source-chart selection, never an acceptance gate.

This layer proves byte preservation and writes fresh files only. Surface validity
belongs to uv_chart_select; invocation identity belongs to the caller. An index
file alone is never a verified production candidate.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
import struct

import numpy as np

from factory.dcc import gltf, gltfcheck
from factory.dcc.model import DccContractError


def _need(value, reason):
    if not value:
        raise DccContractError('chart candidate: '+reason)


def _same_json(left, right):
    # JSON numeric spelling (0 versus 0.0) may change in the JS serializer;
    # booleans must never compare equal to mesh indices or numeric properties.
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_same_json(left[k], right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_same_json(a,b) for a,b in zip(left,right))
    return left == right


def _read(path):
    doc, binary = gltf._read_container(Path(path))
    _need(binary is not None and len(doc.get('buffers', [])) == 1
          and 'uri' not in doc['buffers'][0], 'self-contained GLB required')
    _need(len(doc.get('meshes', [])) == 1
          and len(doc['meshes'][0].get('primitives', [])) == 1, 'one source primitive required')
    prim = doc['meshes'][0]['primitives'][0]
    _need(prim.get('mode', 4) == 4 and 'indices' in prim, 'indexed triangles required')
    indices = gltfcheck.read_accessor(doc, [binary], prim['indices'], 'indices')
    _need(indices.size % 3 == 0 and indices.size > 0 and
          np.all(indices == np.floor(indices)), 'integer triangle indices required')
    indices = indices.astype(np.int64).reshape(-1, 3)
    attrs = prim['attributes']
    p = gltfcheck.read_accessor(doc, [binary], attrs['POSITION'], 'positions')
    u = gltfcheck.read_accessor(doc, [binary], attrs['TEXCOORD_0'], 'uv')
    _need(p.ndim == 2 and p.shape[1] == 3 and u.shape == (len(p), 2)
          and np.isfinite(p).all() and np.isfinite(u).all(), 'finite source attributes required')
    _indices(indices, p)
    return doc, binary, indices, p, u


def _indices(value, p):
    a = np.asarray(value)
    _need(a.dtype.kind in 'iu' and a.ndim == 2 and a.shape[1] == 3 and len(a) > 0,
          'nonempty integer triangle array required')
    _need(np.all(a >= 0) and np.all(a < len(p)), 'index outside source vertices')
    tri = p[a]
    _need(np.all(np.any(np.cross(tri[:,1]-tri[:,0], tri[:,2]-tri[:,0]) != 0, axis=1)),
          'degenerate triangle')
    return a.astype('<u4', copy=False)


def inspect_pair(source, proposal):
    """Verify append-only source preservation; does not accept proposal topology."""
    b, raw, source_indices, p, u = _read(source)
    a, changed, indices, _, _ = _read(proposal)
    _need(changed[:len(raw)] == raw, 'original BIN bytes changed')
    _need(len(a['accessors']) == len(b['accessors'])+1 and
          len(a['bufferViews']) == len(b['bufferViews'])+1, 'one appended index accessor/view required')
    expected = copy.deepcopy(b)
    expected['bufferViews'].append(dict(buffer=0, byteOffset=len(raw), byteLength=indices.size*4, target=34963))
    expected['accessors'].append(dict(bufferView=len(b['bufferViews']), componentType=5125,
                                      count=indices.size, type='SCALAR'))
    expected['meshes'][0]['primitives'][0]['indices'] = len(b['accessors'])
    expected['buffers'][0]['byteLength'] = len(raw)+indices.size*4
    _need(len(changed) == len(raw)+indices.size*4 and _same_json(a, expected),
          'source JSON or appended index layout changed')
    return source_indices, indices, p, u


def write_indices(source, destination, indices):
    """Write a NEW provisional index-only derivative. No overwrite or verdict."""
    source, destination = Path(source), Path(destination)
    _need(source.resolve() != destination.resolve() and not destination.exists(),
          'destination aliases source or already exists')
    doc, binary, _, positions, _ = _read(source)
    a = _indices(indices, positions)
    _need(len(np.unique(np.sort(a, axis=1), axis=0)) == len(a), 'duplicate render-index triangle')
    output_doc = copy.deepcopy(doc)
    output_doc['bufferViews'].append(dict(buffer=0, byteOffset=len(binary), byteLength=a.nbytes, target=34963))
    output_doc['accessors'].append(dict(bufferView=len(doc['bufferViews']),componentType=5125,
                                        count=a.size,type='SCALAR'))
    output_doc['meshes'][0]['primitives'][0]['indices'] = len(doc['accessors'])
    changed = binary+a.tobytes()
    output_doc['buffers'][0]['byteLength'] = len(changed)
    text = json.dumps(output_doc,separators=(',',':'),allow_nan=False).encode()
    text += b' '*(-len(text)%4)
    data = (struct.pack('<III',0x46546c67,2,28+len(text)+len(changed))
            +struct.pack('<II',len(text),0x4e4f534a)+text
            +struct.pack('<II',len(changed),0x004e4942)+changed)
    with destination.open('xb') as stream:
        stream.write(data)
    _, written, _, _ = inspect_pair(source,destination)
    _need(np.array_equal(written,a), 'written selection differs')
    return destination
