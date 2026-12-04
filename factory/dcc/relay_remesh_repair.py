"""Explicit, diagnostic local remesh patches; never an automatic hole filler.

This module returns bytes in memory and has no file-writing or launcher API.
A caller must supply reviewed replacement corners and exact source/remesh hashes.
Only topology and untouched-data preservation are checked here. Source-domain
IDs bind provenance; they do NOT prove projection, coverage, texture transfer,
normal-map parity, visual approval, or release readiness.
"""
from __future__ import annotations

import copy
import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np

from factory.dcc import gltf, gltfcheck
from factory.dcc.adapters.meshoptimizer_js import geometric_topology, _uv_signs
from factory.dcc.model import DccContractError

SCHEMA = 'af-remesh-local-repair/1'
MAX_REMOVED_FACES = 512
MAX_NEW_FACES = 1024


def _need(condition, message):
    if not condition:
        raise DccContractError(message)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _load(path, expected, label):
    raw = Path(path).read_bytes()
    _need(_sha(raw) == expected, f'{label} hash mismatch')
    _need(len(raw) >= 28, 'GLB container too short')
    magic, version, total = struct.unpack_from('<III', raw)
    _need((magic, version, total) == (gltf.GLB_MAGIC, 2, len(raw)), 'unsupported GLB container')
    offset, chunks = 12, []
    while offset < len(raw):
        _need(offset + 8 <= len(raw), 'truncated GLB chunk')
        size, kind = struct.unpack_from('<II', raw, offset); offset += 8
        _need(size % 4 == 0 and offset + size <= len(raw), 'invalid GLB chunk length')
        chunks.append((kind, raw[offset:offset+size])); offset += size
    _need([k for k, _ in chunks] == [gltf.CHUNK_JSON, gltf.CHUNK_BIN], 'exact JSON/BIN GLB required')
    try:
        doc = json.loads(chunks[0][1]); binary = chunks[1][1]
    except (ValueError, UnicodeError) as exc:
        raise DccContractError('malformed GLB JSON') from exc
    _need(doc.get('asset', {}).get('version') == '2.0', 'glTF 2.0 required')
    _need(not any(doc.get(k) for k in ('skins', 'animations', 'extensionsUsed', 'extensionsRequired')), 'unsupported rig/animation/extensions')
    _need(doc.get('scene', 0) == 0 and len(doc.get('scenes', [])) == 1 and
          doc['scenes'][0].get('nodes') == [0] and len(doc.get('nodes', [])) == 1,
          'exact one scene/root owner required')
    node = doc['nodes'][0]
    _need(node.get('mesh') == 0 and not node.get('children') and 'skin' not in node and
          np.array_equal(gltfcheck._local_matrix(node), np.eye(4)), 'identity mesh owner required')
    _need(len(doc.get('meshes', [])) == 1 and len(doc['meshes'][0].get('primitives', [])) == 1,
          'one mesh/primitive required')
    prim = doc['meshes'][0]['primitives'][0]
    _need(prim.get('mode', 4) == 4 and not prim.get('targets') and not prim.get('extensions'), 'unsupported primitive')
    _need(set(prim.get('attributes', {})) == {'POSITION', 'NORMAL', 'TEXCOORD_0'}, 'exact POSITION/NORMAL/TEXCOORD_0 required')
    _need(len(doc.get('buffers', [])) == 1 and 'uri' not in doc['buffers'][0] and
          0 < doc['buffers'][0].get('byteLength', 0) <= len(binary), 'embedded single buffer required')
    _need(all('uri' not in im and 'bufferView' in im for im in doc.get('images', [])), 'embedded images required')
    arrays = {}
    for key, width in (('POSITION', 3), ('NORMAL', 3), ('TEXCOORD_0', 2)):
        ai = prim['attributes'][key]
        _need(type(ai) is int and 0 <= ai < len(doc.get('accessors', [])), 'attribute accessor invalid')
        ac = doc['accessors'][ai]
        _need(ac.get('componentType') == 5126 and ac.get('type') == f'VEC{width}' and
              not ac.get('normalized') and 'sparse' not in ac, 'float32 attributes required')
        arrays[key] = gltfcheck.read_accessor(doc, [binary], ai, key).astype('<f4')
        _need(np.isfinite(arrays[key]).all(), 'nonfinite original attribute')
    count = len(arrays['POSITION'])
    _need(count > 0 and all(len(a) == count for a in arrays.values()), 'attribute counts mismatch')
    faces = gltfcheck.read_accessor(doc, [binary], prim.get('indices'), 'indices')
    _need(len(faces) and faces.size % 3 == 0 and np.isfinite(faces).all() and
          (faces == np.floor(faces)).all() and (faces >= 0).all() and (faces < count).all(), 'invalid original indices')
    return raw, doc, binary, arrays, faces.astype(np.int64).reshape(-1, 3)


def _ids(values, count, label):
    _need(isinstance(values, list) and values and all(type(v) is int and 0 <= v < count for v in values), f'{label} face IDs invalid')
    _need(len(set(values)) == len(values), f'duplicate {label} face IDs')
    return values


def _vector(value, width, label):
    _need(isinstance(value, list) and len(value) == width and all(type(x) in (int, float) for x in value), f'{label} vector invalid')
    _need(np.isfinite(value).all(), f'{label} must be finite')
    with np.errstate(over='ignore'):
        result = np.array(value, dtype='<f4')
    _need(np.isfinite(result).all(), f'{label} must be finite float32')
    return result


def _closed_topology(faces, positions):
    counts = geometric_topology(faces, positions, context='local repair output')
    _need(counts['boundary_edges'] == 0, 'repair output must be closed: boundary edges remain')
    _, labels = np.unique(positions, axis=0, return_inverse=True); w = labels[faces]
    directed = np.concatenate((w[:, [0, 1]], w[:, [1, 2]], w[:, [2, 0]]))
    _, inverse = np.unique(np.sort(directed, axis=1), axis=0, return_inverse=True)
    signs = np.where(directed[:, 0] < directed[:, 1], 1, -1)
    _need(np.all(np.bincount(inverse, weights=signs) == 0), 'repair has inconsistent edge winding')
    # Two faces per edge alone misses two closed fans touching at one vertex.
    links = defaultdict(list)
    for a, b, c in w:
        links[int(a)].append((int(b), int(c)))
        links[int(b)].append((int(c), int(a)))
        links[int(c)].append((int(a), int(b)))
    for vertex, pairs in links.items():
        adjacency = defaultdict(list)
        for a, b in pairs:
            adjacency[a].append(b); adjacency[b].append(a)
        _need(all(len(x) == 2 for x in adjacency.values()), f'nonmanifold vertex link {vertex}')
        visited, pending = set(), [next(iter(adjacency))]
        while pending:
            point = pending.pop()
            if point in visited:
                continue
            visited.add(point); pending.extend(adjacency[point])
        _need(len(visited) == len(adjacency), f'disconnected vertex link {vertex}')
    remaining = set(links); components = 0
    while remaining:
        components += 1
        pending = [remaining.pop()]
        while pending:
            vertex = pending.pop()
            for pair in links[vertex]:
                for other in pair:
                    if other in remaining:
                        remaining.remove(other); pending.append(other)
    return {**counts, 'inconsistent_winding_edges': 0, 'nonmanifold_vertex_links': 0,
            'connected_components': components}


def _import_source_material(document, payload, source_doc, source_binary):
    """Append exact embedded source image bytes and rebase core texture refs."""
    inventory = gltfcheck._texture_inventory(source_doc, [source_binary])
    _need(not inventory['unverified'], 'source material texture inventory is unverified')
    image_offset = len(document.get('images', []))
    texture_offset = len(document.get('textures', []))
    sampler_offset = len(document.get('samplers', []))
    image_bytes = 0
    for image in source_doc.get('images', []):
        view = source_doc['bufferViews'][image['bufferView']]
        _need(view.get('buffer') == 0 and not view.get('byteStride'), 'source image buffer unsupported')
        offset, length = view.get('byteOffset', 0), view['byteLength']
        data = source_binary[offset:offset+length]
        _need(len(data) == length, 'source image buffer truncated')
        payload.extend(b'\0' * (-len(payload) % 4))
        document['bufferViews'].append({'buffer': 0, 'byteOffset': len(payload), 'byteLength': length})
        payload.extend(data); image_bytes += length
        copied = copy.deepcopy(image); copied['bufferView'] = len(document['bufferViews'])-1
        document.setdefault('images', []).append(copied)
    document.setdefault('samplers', []).extend(copy.deepcopy(source_doc.get('samplers', [])))
    for texture in source_doc.get('textures', []):
        copied = copy.deepcopy(texture); copied['source'] += image_offset
        if 'sampler' in copied:
            copied['sampler'] += sampler_offset
        document.setdefault('textures', []).append(copied)
    original_material = source_doc['meshes'][0]['primitives'][0].get('material')
    _need(type(original_material) is int and 0 <= original_material < len(source_doc.get('materials', [])), 'source material index invalid')
    material = copy.deepcopy(source_doc['materials'][original_material])
    for role in ('normalTexture', 'occlusionTexture', 'emissiveTexture'):
        if role in material:
            material[role]['index'] += texture_offset
    pbr = material.get('pbrMetallicRoughness', {})
    for role in ('baseColorTexture', 'metallicRoughnessTexture'):
        if role in pbr:
            pbr[role]['index'] += texture_offset
    material_index = len(document.get('materials', []))
    document.setdefault('materials', []).append(material)
    return material_index, {'materials_added': 1, 'images_added': len(source_doc.get('images', [])),
                            'encoded_image_bytes_added': image_bytes,
                            'source_image_identity': inventory['images']}


def build_diagnostic_repair(source_path, remesh_path, plan):
    """Return `(glb_bytes, report)` for explicitly authored local patches.

    No source projection, corner authoring, automatic deletion, file writing,
    gate acceptance or runtime certification happens here. Every new corner is
    UNVERIFIED for appearance even when its literal UV/normal is well formed.
    """
    _need(isinstance(plan, dict) and set(plan) == {'schema', 'use_scope', 'source_sha256', 'remesh_sha256', 'patches'} and
          plan.get('schema') == SCHEMA and plan.get('use_scope') == 'DIAGNOSTIC_ONLY', 'unsupported plan shape/schema/scope')
    source_raw, source_doc, source_binary, source_arrays, source_faces = _load(source_path, plan['source_sha256'], 'source')
    raw, doc, binary, arrays, faces = _load(remesh_path, plan['remesh_sha256'], 'remesh')
    source_topology = _closed_topology(source_faces, source_arrays['POSITION'])
    patches = plan['patches']
    _need(isinstance(patches, list) and 0 < len(patches) <= 64, 'bounded nonempty patch list required')
    removed, names, added, patch_reports, added_materials = set(), set(), [], [], []
    for patch in patches:
        fields = {'id', 'remove_face_ids', 'source_domain_face_ids', 'corner_transfer', 'replacement_triangles'}
        _need(isinstance(patch, dict) and set(patch) in (fields, fields | {'material_source'}), 'unsupported patch shape')
        material_source = patch.get('material_source', 'REMESH_UNVERIFIED')
        _need(material_source in ('REMESH_UNVERIFIED', 'SOURCE_ATLAS'), 'unsupported patch material source')
        _need(isinstance(patch['id'], str) and patch['id'] and patch['id'] not in names, 'duplicate/invalid patch ID'); names.add(patch['id'])
        _need(patch['corner_transfer'] == 'REQUIRED_UNVERIFIED', 'corner transfer must stay required/unverified')
        ids = _ids(patch['remove_face_ids'], len(faces), 'removed')
        domain = _ids(patch['source_domain_face_ids'], len(source_faces), 'source domain')
        domain_vertices = set(map(int, source_faces[domain].reshape(-1)))
        source_uv_signs = None
        if material_source == 'SOURCE_ATLAS':
            source_uv_signs = set(map(int, _uv_signs(source_faces[domain], source_arrays['TEXCOORD_0'])[0]))
            _need(len(source_uv_signs) == 1 and 0 not in source_uv_signs, 'source domain UV orientation is ambiguous/degenerate')
        _need(not (set(ids) & removed), 'overlapping removed face scopes'); removed.update(ids)
        _need(len(removed) <= MAX_REMOVED_FACES, 'local removed-face bound exceeded')
        triangles = patch['replacement_triangles']
        _need(isinstance(triangles, list) and len(added)+len(triangles) <= MAX_NEW_FACES, 'local replacement-face bound exceeded')
        patch_positions = arrays['POSITION'][faces[ids]].reshape(-1, 3)
        for triangle in triangles:
            _need(isinstance(triangle, list) and len(triangle) == 3, 'three replacement corners required')
            rows = []
            for corner in triangle:
                if material_source == 'SOURCE_ATLAS':
                    _need(isinstance(corner, dict) and set(corner) == {'position', 'source_vertex_id'}, 'unsupported source atlas corner')
                    vertex = corner['source_vertex_id']
                    _need(type(vertex) is int and vertex in domain_vertices, 'source corner is outside declared source domain')
                    row = (_vector(corner['position'], 3, 'position'), source_arrays['NORMAL'][vertex].copy(), source_arrays['TEXCOORD_0'][vertex].copy())
                else:
                    _need(isinstance(corner, dict) and set(corner) == {'position', 'normal', 'uv'}, 'unsupported replacement corner')
                    row = (_vector(corner['position'], 3, 'position'), _vector(corner['normal'], 3, 'normal'), _vector(corner['uv'], 2, 'uv'))
                _need(abs(float(np.linalg.norm(row[1].astype(float)))-1) <= 1e-5, 'replacement normal must be unit length')
                _need(np.all(row[0] >= patch_positions.min(0)) and np.all(row[0] <= patch_positions.max(0)), 'replacement position outside declared patch bounds')
                rows.append(row)
            tri_uv = np.array([r[2] for r in rows]); signs, _ = _uv_signs(np.array([[0, 1, 2]]), tri_uv)
            _need(signs[0] != 0, 'replacement UV triangle is degenerate')
            _need(source_uv_signs is None or int(signs[0]) in source_uv_signs, 'replacement UV orientation contradicts source domain')
            added.append(rows)
            added_materials.append(material_source)
        patch_reports.append({'id': patch['id'], 'removed_faces': sorted(ids), 'replacement_triangles': len(triangles),
                              'source_domain_face_ids': sorted(domain), 'material_source': material_source,
                              'corner_transfer': 'REQUIRED_UNVERIFIED'})
    keep = np.array([i for i in range(len(faces)) if i not in removed], dtype=np.int64)
    _need(len(keep) > 0, 'local repair must retain existing faces')
    keys = ('POSITION', 'NORMAL', 'TEXCOORD_0'); original_count = len(arrays['POSITION'])
    for index, key in enumerate(keys):
        new = np.array([corner[index] for tri in added for corner in tri], dtype='<f4').reshape(-1, arrays[key].shape[1])
        arrays[key] = np.concatenate((arrays[key], new))
    new_faces = np.arange(original_count, original_count+3*len(added), dtype=np.int64).reshape(-1, 3)
    output_faces = np.concatenate((faces[keep], new_faces))
    topology = _closed_topology(output_faces, arrays['POSITION'])
    _need(topology['connected_components'] == source_topology['connected_components'],
          'repair connected component count differs from original source')
    document = copy.deepcopy(doc); payload = bytearray(binary)
    def append(array, kind, component):
        payload.extend(b'\0' * (-len(payload) % 4)); offset = len(payload); data = array.tobytes(); payload.extend(data)
        document['bufferViews'].append({'buffer': 0, 'byteOffset': offset, 'byteLength': len(data)})
        accessor = {'bufferView': len(document['bufferViews'])-1, 'componentType': component, 'count': len(array), 'type': kind}
        if kind == 'VEC3' and array.shape[1] == 3:
            accessor.update(min=array.min(0).tolist(), max=array.max(0).tolist())
        document['accessors'].append(accessor)
        return len(document['accessors'])-1
    prim = document['meshes'][0]['primitives'][0]
    prim['attributes'] = {key: append(arrays[key], f'VEC{arrays[key].shape[1]}', 5126) for key in keys}
    source_selection = np.array([v == 'SOURCE_ATLAS' for v in added_materials], dtype=bool)
    source_import = None
    if np.any(source_selection):
        source_material, source_import = _import_source_material(document, payload, source_doc, source_binary)
        prim['indices'] = append(np.concatenate((faces[keep], new_faces[~source_selection])).astype('<u4').reshape(-1), 'SCALAR', 5125)
        document['meshes'][0]['primitives'].append({'mode': 4, 'attributes': copy.deepcopy(prim['attributes']),
            'indices': append(new_faces[source_selection].astype('<u4').reshape(-1), 'SCALAR', 5125), 'material': source_material})
    else:
        prim['indices'] = append(output_faces.astype('<u4').reshape(-1), 'SCALAR', 5125)
    document['buffers'][0]['byteLength'] = len(payload)
    text = gltf._pad(json.dumps(document, separators=(',', ':'), allow_nan=False).encode(), b' ')
    chunk = gltf._pad(bytes(payload), b'\0')
    result = (struct.pack('<III', gltf.GLB_MAGIC, 2, 28+len(text)+len(chunk))
              + struct.pack('<II', len(text), gltf.CHUNK_JSON)+text
              + struct.pack('<II', len(chunk), gltf.CHUNK_BIN)+chunk)
    report = {'schema': 'af-remesh-local-repair-report/1', 'status': 'DIAGNOSTIC_REPAIR_BUILT', 'acceptance_gate': False,
              'source_sha256': _sha(source_raw), 'remesh_sha256': _sha(raw), 'output_sha256': _sha(result),
              'plan_sha256': _sha(json.dumps(plan, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()),
              'removed_original_faces': sorted(removed), 'retained_original_face_ids_in_output_order': keep.tolist(),
              'output_triangles': len(output_faces), 'topology': topology, 'patches': patch_reports,
              'source_material_import': source_import,
              'preserved': ['all original binary bytes', 'all original attribute rows', 'all untouched face index triples',
                            'embedded image bytes', 'material/texture bindings', 'scene/node structure'],
              'appearance': 'UNVERIFIED_SOURCE_TRANSFER_REQUIRED',
              'unverified': ['source-domain ownership and surface coverage', 'self-intersections and embedding',
                             'edited corner normals and texture fidelity', 'normal-map tangent parity', 'runtime behavior'],
              'file_writes': 0}
    return result, report
