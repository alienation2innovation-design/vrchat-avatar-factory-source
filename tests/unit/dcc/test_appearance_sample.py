"""Addressed, read-only appearance measurements; no optimizer/renderer calls."""
import copy
import hashlib
import io
import json
import struct
import zlib

import numpy as np
import pytest
from PIL import Image

from factory.dcc import appearance_sample as sample
from factory.dcc.model import DccContractError


def asset(path, *, uv=None, normal=None, pixels=None, mr=None, edit=None, position=None,
          encoded_base=None):
    p = np.array(position or [[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype='<f4')
    n = np.array(normal or [[0, 0, 1]] * 3, dtype='<f4')
    uv = np.array(uv or [[0.25, 0.25], [0.5, 0.25], [0.25, 0.5]], dtype='<f4')
    doc = {'asset': {'version': '2.0'}, 'nodes': [{'mesh': 0}],
           'scenes': [{'nodes': [0]}], 'scene': 0,
           'meshes': [{'primitives': [{'attributes': {'POSITION': 0, 'NORMAL': 1,
                                                     'TEXCOORD_0': 2},
                                       'indices': 3, 'material': 0}]}],
           'bufferViews': [], 'accessors': [], 'images': [], 'textures': [],
           'samplers': [{'magFilter': 9729, 'minFilter': 9987,
                         'wrapS': 10497, 'wrapT': 10497}],
           'materials': [{'pbrMetallicRoughness': {
               'baseColorTexture': {'index': 0},
               'metallicRoughnessTexture': {'index': 1}}}]}
    binary = bytearray()
    for arr, kind, component in [(p, 'VEC3', 5126), (n, 'VEC3', 5126),
                                  (uv, 'VEC2', 5126),
                                  (np.array([0, 1, 2], dtype='<u4'), 'SCALAR', 5125)]:
        doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': arr.nbytes})
        doc['accessors'].append({'bufferView': len(doc['bufferViews']) - 1,
                                 'componentType': component, 'count': len(arr), 'type': kind})
        binary.extend(arr.tobytes())
    for values in [pixels if pixels is not None else [[[128, 64, 32, 255]] * 2] * 2,
                   mr if mr is not None else [[[255, 128, 64, 255]] * 2] * 2]:
        out = io.BytesIO()
        Image.fromarray(np.array(values, dtype=np.uint8)).save(out, format='PNG')
        png = encoded_base if encoded_base is not None and not doc['images'] else out.getvalue()
        doc['bufferViews'].append({'buffer': 0, 'byteOffset': len(binary), 'byteLength': len(png)})
        doc['images'].append({'bufferView': len(doc['bufferViews']) - 1, 'mimeType': 'image/png'})
        doc['textures'].append({'source': len(doc['images']) - 1, 'sampler': 0})
        binary.extend(png)
        binary.extend(b'\0' * (-len(binary) % 4))
    doc['buffers'] = [{'byteLength': len(binary)}]
    if edit:
        edit(doc)
    raw = json.dumps(doc, separators=(',', ':')).encode()
    raw += b' ' * (-len(raw) % 4)
    path.write_bytes(struct.pack('<III', 0x46546C67, 2, 28 + len(raw) + len(binary))
                     + struct.pack('<II', len(raw), 0x4E4F534A) + raw
                     + struct.pack('<II', len(binary), 0x004E4942) + binary)
    return path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def request(a, b):
    return {'schema': 'af-appearance-samples/1',
            'source_sha256': sha(a), 'derivative_sha256': sha(b),
            'source_domain': {'name': 'fixture-face', 'face_ids': [0], 'material': 0},
            'derivative_material': 0, 'max_samples': 32,
            'tolerances': {'base_color_linear_abs': 0.01, 'metallic_abs': 0.01,
                           'roughness_abs': 0.01, 'normal_degrees': 1.0,
                           'source_distance': 0.01},
            'samples': [{'id': 'sample-0', 'derivative_face': 0,
                         'barycentric': [1/3, 1/3, 1/3], 'source_face': 0}]}


def test_source_self_is_sample_match_not_appearance_certification(tmp_path):
    a = asset(tmp_path / 'a.glb')
    before = a.read_bytes()
    r = sample.measure(a, a, request(a, a))
    assert r['status'] == 'SAMPLED_WITHIN_TOLERANCES'
    assert r['acceptance_gate'] is False
    assert r['full_appearance'] == 'UNVERIFIED'
    assert {'mip_filtering', 'tangent_space_normal_map', 'unsampled_surface',
            'rendered_lighting'} <= set(r['unverified'])
    row = r['samples'][0]
    assert row['source']['face_id'] == 0
    assert row['source']['vertex_ids'] == [0, 1, 2]
    assert row['source']['barycentric'] == pytest.approx([1/3] * 3)
    assert row['source']['normal'] == [0, 0, 1]
    assert row['source_distance'] == pytest.approx(0)
    assert row['source']['metallic'] == pytest.approx(64/255)
    assert row['source']['roughness'] == pytest.approx(128/255)
    assert len(row['source']['texture_samples']['baseColorTexture']['texels']) == 4
    assert a.read_bytes() == before


def test_constant_material_matches_across_different_uvs(tmp_path):
    a = asset(tmp_path / 'a.glb')
    b = asset(tmp_path / 'b.glb', uv=[[2.1, -0.2], [2.3, -0.2], [2.1, 0.0]])
    r = sample.measure(a, b, request(a, b))
    assert r['status'] == 'SAMPLED_WITHIN_TOLERANCES'
    assert r['samples'][0]['source']['uv'] != r['samples'][0]['derivative']['uv']


def test_bilinear_decodes_srgb_before_blending_and_keeps_mr_linear(tmp_path):
    a = asset(tmp_path / 'a.glb', uv=[[.5, .25]] * 3,
              pixels=[[[0, 0, 0, 0], [255, 255, 255, 255]]] * 2,
              mr=[[[0, 0, 255, 0], [255, 255, 0, 255]]] * 2)
    row = sample.measure(a, a, request(a, a))['samples'][0]['source']
    assert row['base_color_linear'] == pytest.approx([.5, .5, .5, .5])
    assert row['roughness'] == pytest.approx(.5)
    assert row['metallic'] == pytest.approx(.5)
    assert [t['xy'] for t in row['texture_samples']['baseColorTexture']['texels']] == [[0, 0], [1, 0], [0, 1], [1, 1]]


def test_texture_origin_is_upper_left_and_factors_are_linear(tmp_path):
    def edit(d):
        d['materials'][0]['pbrMetallicRoughness'].update(
            baseColorFactor=[.5, .25, 1, .5], metallicFactor=.4, roughnessFactor=.8)
    a = asset(tmp_path / 'a.glb', uv=[[.25, .25]] * 3,
              pixels=[[[255, 0, 0, 128], [0, 0, 255, 255]],
                      [[0, 255, 0, 255], [255, 255, 255, 255]]], edit=edit)
    row = sample.measure(a, a, request(a, a))['samples'][0]['source']
    assert row['base_color_linear'] == pytest.approx([.5, 0, 0, 128/255*.5])
    assert row['metallic'] == pytest.approx(64/255*.4)
    assert row['roughness'] == pytest.approx(128/255*.8)


def test_heel_style_nonreversed_uv_can_sample_black_padding(tmp_path):
    pixels = [[[244, 119, 97, 255]] * 4 + [[16, 19, 28, 255]] * 4] * 8
    uva = [[.2, .2], [.2, .3], [.3, .2]]
    uvb = [[.7, .2], [.7, .3], [.8, .2]]
    for uv in [uva, uvb]:
        assert np.linalg.det(np.array(uv)[1:] - uv[0]) < 0
    a = asset(tmp_path / 'a.glb', uv=uva, pixels=pixels)
    b = asset(tmp_path / 'b.glb', uv=uvb, pixels=pixels)
    r = sample.measure(a, b, request(a, b))
    assert r['status'] == 'SAMPLED_MISMATCH'
    row = r['samples'][0]
    assert row['deltas']['base_color_linear_abs'] > .8
    assert row['failed_dimensions'] == ['base_color_linear_abs']


def test_interpolated_normal_change_is_detected(tmp_path):
    a = asset(tmp_path / 'a.glb')
    b = asset(tmp_path / 'b.glb', normal=[[0, 1, 0], [0, 0, 1], [0, 0, 1]])
    r = sample.measure(a, b, request(a, b))
    assert r['status'] == 'SAMPLED_MISMATCH'
    row = r['samples'][0]
    assert row['deltas']['normal_degrees'] == pytest.approx(26.565051177, abs=1e-8)


@pytest.mark.parametrize('field', ['source_sha256', 'derivative_sha256'])
def test_wrong_file_identity_refused(tmp_path, field):
    a = asset(tmp_path / 'a.glb')
    req = request(a, a); req[field] = '0' * 64
    with pytest.raises(DccContractError, match='sha256'):
        sample.measure(a, a, req)


def test_wrong_domain_refused(tmp_path):
    a = asset(tmp_path / 'a.glb')
    req = request(a, a); req['samples'][0]['source_face'] = 1
    with pytest.raises(DccContractError, match='domain'):
        sample.measure(a, a, req)


@pytest.mark.parametrize('mutation', ['declared-source', 'declared-derivative', 'changed-factor'])
def test_wrong_material_refused(tmp_path, mutation):
    a = asset(tmp_path / 'a.glb')
    def edit(d):
        d['materials'][0]['pbrMetallicRoughness']['roughnessFactor'] = .2
    b = asset(tmp_path / 'b.glb', edit=edit if mutation == 'changed-factor' else None)
    req = request(a, b)
    if mutation == 'declared-source': req['source_domain']['material'] = 1
    if mutation == 'declared-derivative': req['derivative_material'] = 1
    with pytest.raises(DccContractError, match='material'):
        sample.measure(a, b, req)


@pytest.mark.parametrize('key,value', [('magFilter', 9728), ('minFilter', 9984),
                                      ('wrapS', 123), ('magFilter', None)])
def test_unsupported_or_unspecified_sampler_refused(tmp_path, key, value):
    def edit(d):
        d['samplers'][0][key] = value
    a = asset(tmp_path / 'a.glb', edit=edit)
    with pytest.raises(DccContractError, match='sampler'):
        sample.measure(a, a, request(a, a))


def test_exhausted_budget_refuses_all_instead_of_partial_success(tmp_path):
    a = asset(tmp_path / 'a.glb')
    req = request(a, a); req['max_samples'] = 1
    req['samples'].append(dict(req['samples'][0], id='second'))
    with pytest.raises(DccContractError, match='sample budget'):
        sample.measure(a, a, req)


@pytest.mark.parametrize('bary', [[-1, 1, 1], [0, 0, 0], [float('nan'), 0, 1], [1, 0]])
def test_invalid_surface_address_refused(tmp_path, bary):
    a = asset(tmp_path / 'a.glb'); req = request(a, a)
    req['samples'][0]['barycentric'] = bary
    with pytest.raises(DccContractError, match='barycentric'):
        sample.measure(a, a, req)


@pytest.mark.parametrize('mutation', ['extensions', 'vertex-color', 'external-image',
                                     'transform', 'second-owner', 'unknown-request'])
def test_unsupported_input_is_not_silently_ignored(tmp_path, mutation):
    def edit(d):
        if mutation == 'extensions': d['materials'][0]['extensions'] = {'KHR_materials_unlit': {}}
        if mutation == 'vertex-color': d['meshes'][0]['primitives'][0]['attributes']['COLOR_0'] = 1
        if mutation == 'external-image': d['images'][0] = {'uri': 'must-not-be-read.png'}
        if mutation == 'transform': d['nodes'][0]['translation'] = [0, 0, 2]
        if mutation == 'second-owner': d['nodes'].append({'mesh': 0})
    a = asset(tmp_path / 'a.glb', edit=edit); req = request(a, a)
    if mutation == 'unknown-request': req['trust_me'] = True
    with pytest.raises(DccContractError):
        sample.measure(a, a, req)


def test_constant_factors_without_maps_are_supported(tmp_path):
    def edit(d):
        d['materials'][0]['pbrMetallicRoughness'] = {'baseColorFactor': [.2, .3, .4, 1],
                                                   'metallicFactor': .6, 'roughnessFactor': .8}
    a = asset(tmp_path / 'a.glb', edit=edit)
    row = sample.measure(a, a, request(a, a))['samples'][0]['source']
    assert row['base_color_linear'] == [.2, .3, .4, 1]
    assert row['metallic'] == .6 and row['roughness'] == .8
    assert row['texture_samples'] == {}


def test_output_is_deterministic_serializable_and_binds_request(tmp_path):
    a = asset(tmp_path / 'a.glb'); req = request(a, a)
    r = sample.measure(a, a, req)
    assert sample.measure(a, a, copy.deepcopy(req)) == r
    json.dumps(r, allow_nan=False)
    assert r['request_sha256'] == hashlib.sha256(json.dumps(
        req, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def test_repeat_wrap_bilinear_footprint_crosses_both_image_edges(tmp_path):
    a = asset(tmp_path / 'a.glb', uv=[[0, 0]] * 3,
              pixels=[[[0, 0, 0, 255], [255, 255, 255, 255]],
                      [[255, 255, 255, 255], [0, 0, 0, 255]]])
    row = sample.measure(a, a, request(a, a))['samples'][0]['source']
    assert row['base_color_linear'] == pytest.approx([.5, .5, .5, 1])
    texels = row['texture_samples']['baseColorTexture']['texels']
    assert [t['xy'] for t in texels] == [[1, 1], [0, 1], [1, 0], [0, 0]]
    assert [t['weight'] for t in texels] == [.25] * 4


def test_wrong_correspondence_distance_refused(tmp_path):
    a = asset(tmp_path / 'a.glb')
    b = asset(tmp_path / 'b.glb', position=[[0, 0, 1], [1, 0, 1], [0, 1, 1]])
    with pytest.raises(DccContractError, match='correspondence distance'):
        sample.measure(a, b, request(a, b))


def test_mr_mismatch_does_not_require_color_mismatch(tmp_path):
    mr = [[[255, 255, 0, 255]] * 4 + [[255, 0, 255, 255]] * 4] * 8
    a = asset(tmp_path / 'a.glb', uv=[[.2, .2], [.2, .3], [.3, .2]], mr=mr)
    b = asset(tmp_path / 'b.glb', uv=[[.7, .2], [.7, .3], [.8, .2]], mr=mr)
    row = sample.measure(a, b, request(a, b))['samples'][0]
    assert row['failed_dimensions'] == ['metallic_abs', 'roughness_abs']
    assert row['deltas']['metallic_abs'] == pytest.approx(1)
    assert row['deltas']['roughness_abs'] == pytest.approx(1)


def test_cli_exit_codes_distinguish_measurement_from_refusal(tmp_path, capsys):
    a = asset(tmp_path / 'a.glb'); req = request(a, a)
    rpath = tmp_path / 'request.json'; rpath.write_text(json.dumps(req))
    assert sample.main([str(a), str(a), str(rpath)]) == 0
    assert json.loads(capsys.readouterr().out)['full_appearance'] == 'UNVERIFIED'
    b = asset(tmp_path / 'b.glb', normal=[[0, 1, 0]] * 3)
    rpath.write_text(json.dumps(request(a, b)))
    assert sample.main([str(a), str(b), str(rpath)]) == 1
    assert json.loads(capsys.readouterr().out)['status'] == 'SAMPLED_MISMATCH'
    req['source_sha256'] = '0' * 64; rpath.write_text(json.dumps(req))
    assert sample.main([str(a), str(a), str(rpath)]) == 2
    r = json.loads(capsys.readouterr().out)
    assert r['status'] == 'REFUSED' and not r['acceptance_gate']


def test_mutated_source_during_load_is_refused(tmp_path, monkeypatch):
    a = asset(tmp_path / 'a.glb'); req = request(a, a)
    original = sample.gltf._read_container
    def changed(path):
        doc, binary = original(path)
        path.write_bytes(path.read_bytes() + b'changed')
        return doc, binary
    monkeypatch.setattr(sample.gltf, '_read_container', changed)
    with pytest.raises(DccContractError, match='sha256 changed'):
        sample.measure(a, a, req)


def test_rgb16_png_is_refused_before_pillow_silently_discards_low_bits(tmp_path):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    png = (b'\x89PNG\r\n\x1a\n'
           + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 16, 2, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress(b'\0' + struct.pack('>HHH', 32769, 16385, 8193)))
           + chunk(b'IEND', b''))
    # Pillow exposes this valid 16-bit/channel RGB PNG as 8-bit RGB; mode alone
    # cannot establish the precision this bounded sampler promises to measure.
    assert Image.open(io.BytesIO(png)).mode == 'RGB'
    a = asset(tmp_path / 'a.glb', encoded_base=png)
    with pytest.raises(DccContractError, match='bit depth'):
        sample.measure(a, a, request(a, a))


def test_sampler_extensions_are_refused_instead_of_ignored(tmp_path):
    def edit(d):
        d['samplers'][0]['extensions'] = {'UNSUPPORTED_filter': {}}
    a = asset(tmp_path / 'a.glb', edit=edit)
    with pytest.raises(DccContractError, match='sampler'):
        sample.measure(a, a, request(a, a))


@pytest.mark.parametrize('mutation', ['no-default', 'wrong-default', 'no-root', 'extra-scene'])
def test_scene_membership_is_explicit_and_not_inferred(tmp_path, mutation):
    def edit(d):
        if mutation == 'no-default': del d['scene']
        if mutation == 'wrong-default': d['scene'] = 1
        if mutation == 'no-root': d['scenes'][0]['nodes'] = []
        if mutation == 'extra-scene': d['scenes'].append({'nodes': [0]})
    a = asset(tmp_path / 'a.glb', edit=edit)
    with pytest.raises(DccContractError, match='scene'):
        sample.measure(a, a, request(a, a))
