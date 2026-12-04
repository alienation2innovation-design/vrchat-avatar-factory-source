"""Synthetic local patch controls. No real avatar is read or repaired."""
import copy
import hashlib
import importlib
import importlib.util
import json
import struct

import numpy as np
import pytest

from factory.dcc import gltfcheck
from factory.dcc.model import DccContractError

NAME = 'factory.dcc.relay_remesh_repair'


def api():
    assert importlib.util.find_spec(NAME), 'bounded local patch utility is missing'
    return importlib.import_module(NAME)


def encode(doc, binary):
    raw = json.dumps(doc, separators=(',', ':')).encode()
    raw += b' ' * (-len(raw) % 4)
    binary += b'\0' * (-len(binary) % 4)
    return (struct.pack('<III', 0x46546C67, 2, 28 + len(raw) + len(binary))
            + struct.pack('<II', len(raw), 0x4E4F534A) + raw
            + struct.pack('<II', len(binary), 0x004E4942) + binary)


def scene(vertices, faces):
    pos = np.asarray(vertices, dtype='<f4')
    normals = np.tile(np.array([0, 0, 1], dtype='<f4'), (len(pos), 1))
    uv = (pos[:, :2] + 2) / 4
    # Reverse V so the source charts use the same negative UV orientation as Relay.
    uv[:, 1] = 1 - uv[:, 1]
    arrays = [pos, normals, uv, np.asarray(faces, dtype='<u4').reshape(-1)]
    doc = {'asset': {'version': '2.0'}, 'scene': 0, 'scenes': [{'nodes': [0]}],
           'nodes': [{'mesh': 0}], 'meshes': [{'primitives': [{'attributes': {
               'POSITION': 0, 'NORMAL': 1, 'TEXCOORD_0': 2}, 'indices': 3, 'material': 0}]}],
           'accessors': [], 'bufferViews': [], 'buffers': [],
           'materials': [{'pbrMetallicRoughness': {'baseColorTexture': {'index': 0}}}],
           'textures': [{'source': 0}], 'images': [{'bufferView': 4, 'mimeType': 'image/png'}]}
    binary = b''
    for a, kind, comp in zip(arrays, ['VEC3', 'VEC3', 'VEC2', 'SCALAR'], [5126]*3+[5125]):
        doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': a.nbytes})
        doc['accessors'].append({'bufferView': len(doc['bufferViews'])-1, 'componentType': comp,
                                 'type': kind, 'count': len(a)})
        binary += a.tobytes()
    image = b'unchanged embedded image control'
    doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': len(image)})
    binary += image
    doc['buffers'] = [{'byteLength': len(binary)}]
    return doc, binary, arrays


def corner(arrays, vertex):
    return {'position': arrays[0][vertex].tolist(), 'normal': arrays[1][vertex].tolist(),
            'uv': arrays[2][vertex].tolist()}


@pytest.fixture
def fixture(tmp_path):
    # A concave prism. Its wrong top diagonal creates one backwards triangle,
    # while edge incidence and winding remain closed. Replacing that diagonal
    # repairs the local fold without reversing an isolated face.
    vertices = [[0, 0, 0], [-1, 0, 0], [1, .5, 0], [0, -1, 0]]
    vertices += [[x, y, -1] for x, y, _ in vertices]
    source_faces = [[0, 1, 3], [0, 3, 2], [4, 7, 5], [4, 6, 7]]
    for a, b in [(0, 1), (1, 3), (3, 2), (2, 0)]:
        source_faces += [[a, a+4, b], [b, a+4, b+4]]
    target_faces = [[0, 1, 2], [2, 1, 3]] + source_faces[2:]
    sd, sb, arrays = scene(vertices, source_faces)
    td, tb, _ = scene(vertices, target_faces)
    source, target = tmp_path/'source.glb', tmp_path/'target.glb'
    source.write_bytes(encode(sd, sb)); target.write_bytes(encode(td, tb))
    plan = {'schema': 'af-remesh-local-repair/1', 'use_scope': 'DIAGNOSTIC_ONLY',
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'remesh_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
            'patches': [{'id': 'folded-top', 'remove_face_ids': [0, 1],
                         'source_domain_face_ids': [0, 1],
                         'corner_transfer': 'REQUIRED_UNVERIFIED',
                         'replacement_triangles': [[corner(arrays, v) for v in face]
                                                   for face in source_faces[:2]]}]}
    return source, target, plan, td, tb, arrays, np.asarray(target_faces)


def test_local_fold_repair_keeps_all_outside_faces_arrays_images_and_materials(fixture, tmp_path):
    source, target, plan, td, tb, arrays, old_faces = fixture
    before = target.read_bytes()
    data, report = api().build_diagnostic_repair(source, target, plan)
    out = tmp_path/'checked-synthetic.glb'; out.write_bytes(data)
    od, buffers = gltfcheck.load_document(out); op = od['meshes'][0]['primitives'][0]
    of = gltfcheck.read_accessor(od, buffers, op['indices'], 'indices').astype(int).reshape(-1, 3)
    assert np.array_equal(of[:10], old_faces[2:])
    for i, key in enumerate(('POSITION', 'NORMAL', 'TEXCOORD_0')):
        actual = gltfcheck.read_accessor(od, buffers, op['attributes'][key], key)
        assert np.array_equal(actual[:8], arrays[i])
    assert buffers[0][:len(tb)] == tb
    for key in ('materials', 'textures', 'images', 'nodes', 'scenes'):
        assert od[key] == td[key]
    assert target.read_bytes() == before
    assert report['removed_original_faces'] == [0, 1]
    assert report['output_triangles'] == 12
    assert report['topology']['boundary_edges'] == 0
    assert report['acceptance_gate'] is False
    assert report['appearance'] == 'UNVERIFIED_SOURCE_TRANSFER_REQUIRED'
    assert report['status'] == 'DIAGNOSTIC_REPAIR_BUILT'


def test_does_not_accept_reversing_single_face_as_closed_repair(fixture):
    source, target, plan, _, _, arrays, _ = fixture
    plan['patches'][0]['remove_face_ids'] = [0]
    plan['patches'][0]['replacement_triangles'] = [[corner(arrays, v) for v in [0, 2, 1]]]
    with pytest.raises(DccContractError, match='winding'):
        api().build_diagnostic_repair(source, target, plan)


def test_refuses_deleting_patch_as_if_it_were_extraneous(fixture):
    source, target, plan, *_ = fixture
    plan['patches'][0]['replacement_triangles'] = []
    with pytest.raises(DccContractError, match='closed|boundary'):
        api().build_diagnostic_repair(source, target, plan)


def test_refuses_duplicate_replacement_faces(fixture):
    source, target, plan, *_ = fixture
    plan['patches'][0]['replacement_triangles'] *= 2
    with pytest.raises(DccContractError, match='topology'):
        api().build_diagnostic_repair(source, target, plan)


@pytest.mark.parametrize('mutation, message', [
    (lambda p: p.update(source_sha256='0'*64), 'source hash'),
    (lambda p: p.update(remesh_sha256='0'*64), 'remesh hash'),
    (lambda p: p.update(use_scope='PRODUCTION'), 'scope'),
    (lambda p: p['patches'][0].update(corner_transfer='APPROVED'), 'transfer'),
    (lambda p: p['patches'][0].update(remove_face_ids=[0, 0]), 'face'),
    (lambda p: p['patches'][0].update(remove_face_ids=[-1]), 'face'),
    (lambda p: p['patches'][0].update(remove_face_ids=[True]), 'face'),
    (lambda p: p['patches'][0].update(source_domain_face_ids=[999]), 'source domain'),
    (lambda p: p['patches'].append(copy.deepcopy(p['patches'][0])), 'overlap|duplicate'),
    (lambda p: p['patches'][0]['replacement_triangles'][0][0].update(position=[float('nan'), 0, 0]), 'finite'),
    (lambda p: p['patches'][0]['replacement_triangles'][0][0].update(normal=[0, 0, 0]), 'normal'),
    (lambda p: p['patches'][0]['replacement_triangles'][0][0].update(uv=[.5]), 'uv'),
])
def test_refuses_unbound_ambiguous_or_malformed_plans(fixture, mutation, message):
    source, target, plan, *_ = fixture; mutation(plan)
    with pytest.raises(DccContractError, match=message):
        api().build_diagnostic_repair(source, target, plan)


def test_rejects_uv_degenerate_replacement_even_with_valid_geometry(fixture):
    source, target, plan, *_ = fixture
    for corner_row in plan['patches'][0]['replacement_triangles'][0]:
        corner_row['uv'] = [.5, .5]
    with pytest.raises(DccContractError, match='UV'):
        api().build_diagnostic_repair(source, target, plan)


def test_refuses_scene_with_second_owner_before_repair(fixture):
    source, target, plan, td, tb, *_ = fixture
    td['nodes'].append({'mesh': 0})
    target.write_bytes(encode(td, tb)); plan['remesh_sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
    with pytest.raises(DccContractError, match='owner'):
        api().build_diagnostic_repair(source, target, plan)


def test_refuses_metadata_claim_of_corner_transfer_with_hidden_extra_key(fixture):
    source, target, plan, *_ = fixture
    plan['patches'][0]['replacement_triangles'][0][0]['approved'] = True
    with pytest.raises(DccContractError, match='corner'):
        api().build_diagnostic_repair(source, target, plan)


def source_atlas_plan(fixture):
    source, target, plan, *_ = fixture
    patch = plan['patches'][0]
    patch['material_source'] = 'SOURCE_ATLAS'
    patch['replacement_triangles'] = [[{'position': c['position'], 'source_vertex_id': v}
                                      for c, v in zip(tri, ids)]
                                     for tri, ids in zip(patch['replacement_triangles'], [[0, 1, 3], [0, 3, 2]])]
    return source, target, plan


def test_source_atlas_patch_imports_source_material_without_changing_existing_bindings(fixture, tmp_path):
    source, target, plan = source_atlas_plan(fixture)
    sd, buffers = gltfcheck.load_document(source)
    sd['materials'][0]['pbrMetallicRoughness']['baseColorFactor'] = [.7, .8, 1, 1]
    source.write_bytes(encode(sd, buffers[0])); plan['source_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    data, report = api().build_diagnostic_repair(source, target, plan)
    output = tmp_path/'synthetic-source-atlas.glb'; output.write_bytes(data)
    doc, bins = gltfcheck.load_document(output)
    primitives = doc['meshes'][0]['primitives']
    assert len(primitives) == 2
    assert primitives[0]['material'] == 0 and primitives[1]['material'] == 1
    assert doc['materials'][0] == fixture[3]['materials'][0]
    imported = doc['materials'][1]['pbrMetallicRoughness']
    assert imported['baseColorFactor'] == [.7, .8, 1, 1]
    assert imported['baseColorTexture']['index'] == 1
    assert doc['textures'][1]['source'] == 1
    iv = doc['bufferViews'][doc['images'][1]['bufferView']]
    copied = bins[0][iv['byteOffset']:iv['byteOffset']+iv['byteLength']]
    assert copied == b'unchanged embedded image control'
    for key in ('NORMAL', 'TEXCOORD_0'):
        out_rows = gltfcheck.read_accessor(doc, bins, primitives[1]['attributes'][key], key)
        raw_rows = gltfcheck.read_accessor(sd, buffers, sd['meshes'][0]['primitives'][0]['attributes'][key], key)
        assert np.array_equal(out_rows[8:], raw_rows[[0, 1, 3, 0, 3, 2]])
    assert report['source_material_import']['materials_added'] == 1
    assert report['source_material_import']['encoded_image_bytes_added'] == len(copied)
    assert report['appearance'] == 'UNVERIFIED_SOURCE_TRANSFER_REQUIRED'


def test_source_atlas_corner_must_belong_to_declared_source_face_domain(fixture):
    source, target, plan = source_atlas_plan(fixture)
    plan['patches'][0]['replacement_triangles'][0][0]['source_vertex_id'] = 7
    with pytest.raises(DccContractError, match='source corner.*domain'):
        api().build_diagnostic_repair(source, target, plan)


def test_source_atlas_corner_cannot_smuggle_manual_uv_or_normal(fixture):
    source, target, plan = source_atlas_plan(fixture)
    plan['patches'][0]['replacement_triangles'][0][0]['uv'] = [.1, .2]
    with pytest.raises(DccContractError, match='corner'):
        api().build_diagnostic_repair(source, target, plan)


def test_attached_triangle_removal_preserves_original_closed_shell(fixture):
    source, target, plan, *_ = fixture
    sd, sb = gltfcheck.load_document(source)
    sp = sd['meshes'][0]['primitives'][0]
    pos = gltfcheck.read_accessor(sd, sb, sp['attributes']['POSITION'], 'positions')
    faces = gltfcheck.read_accessor(sd, sb, sp['indices'], 'indices').astype(int).reshape(-1, 3)
    td, tb, _ = scene(np.vstack((pos, [[0, -.2, .2]])), np.vstack((faces, [[0, 1, 8]])))
    target.write_bytes(encode(td, tb)); plan['remesh_sha256'] = hashlib.sha256(target.read_bytes()).hexdigest()
    plan['patches'][0].update(remove_face_ids=[12], replacement_triangles=[])
    _, report = api().build_diagnostic_repair(source, target, plan)
    assert report['removed_original_faces'] == [12]
    assert report['output_triangles'] == 12
    assert report['topology']['boundary_edges'] == 0
    assert report['topology']['overused_edges'] == 0
    assert report['appearance'] == 'UNVERIFIED_SOURCE_TRANSFER_REQUIRED'


def test_rejects_replacement_position_outside_declared_local_patch(fixture):
    source, target, plan, *_ = fixture
    plan['patches'][0]['replacement_triangles'][0][0]['position'] = [100, 0, 0]
    with pytest.raises(DccContractError, match='patch bounds'):
        api().build_diagnostic_repair(source, target, plan)


def test_source_atlas_refuses_new_uv_reversal_against_its_declared_source_domain(fixture):
    source, target, plan = source_atlas_plan(fixture)
    tri = plan['patches'][0]['replacement_triangles'][0]
    tri[1]['source_vertex_id'], tri[2]['source_vertex_id'] = tri[2]['source_vertex_id'], tri[1]['source_vertex_id']
    with pytest.raises(DccContractError, match='UV orientation'):
        api().build_diagnostic_repair(source, target, plan)


def test_refuses_closed_disconnected_surface_added_inside_patch_bounds(fixture):
    source, target, plan, *_ = fixture
    p = [[-.1, -.1, 0], [.1, -.1, 0], [.1, .1, 0], [-.1, .07, 0]]
    # A combinatorially closed tetrahedron embedded in the patch plane.
    # It is not an allowed extra component even though every edge has two faces.
    for face in [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]:
        plan['patches'][0]['replacement_triangles'].append([
            {'position': p[v], 'normal': [0, 0, 1], 'uv': [(p[v][0]+2)/4, (2-p[v][1])/4]} for v in face])
    with pytest.raises(DccContractError, match='connected component'):
        api().build_diagnostic_repair(source, target, plan)
