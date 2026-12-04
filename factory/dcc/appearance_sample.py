"""Finite addressed appearance measurements, never a surface/visual certificate.

Only a single static, identity-transform GLB primitive is supported. Source
correspondence is caller-addressed, not inferred by nearest-surface guessing.
No model, image, material or invocation record is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from factory.dcc import gltf
from factory.dcc.gltfcheck import _texture_inventory, read_accessor
from factory.dcc.model import DccContractError
from factory.preserve.distance import closest_point_on_triangles

MAX_SAMPLES = 256
MAX_DOMAIN_FACES = 100_000
MAX_IMAGE_PIXELS = 4096 * 4096
DIMENSIONS = ('base_color_linear_abs', 'metallic_abs', 'roughness_abs',
              'normal_degrees', 'source_distance')
UNVERIFIED = ['mip_filtering', 'tangent_space_normal_map', 'unsampled_surface',
              'rendered_lighting', 'material_emission_and_occlusion',
              'global_source_correspondence', 'animation_and_deformation']


class AppearanceRefused(DccContractError):
    """A request is outside this diagnostic's explicit measurement contract."""


def _refuse(message):
    raise AppearanceRefused(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def _file_sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _keys(value, expected, label):
    if not isinstance(value, dict) or set(value) != set(expected):
        _refuse(f'{label}: requires exactly {sorted(expected)}')


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        _refuse(f'{label}: invalid integer')
    return value


def _number(value, label, maximum=None):
    if (type(value) not in (float, int) or not math.isfinite(value) or value < 0
            or (maximum is not None and value > maximum)):
        _refuse(f'{label}: invalid finite nonnegative number')
    return float(value)


def _vector(value, size, label, *, unit_range=False):
    if not isinstance(value, list) or len(value) != size:
        _refuse(f'{label}: expected {size} numbers')
    if any(type(x) not in (float, int) or not math.isfinite(x) for x in value):
        _refuse(f'{label}: nonfinite or nonnumeric component')
    if unit_range and any(x < 0 or x > 1 for x in value):
        _refuse(f'{label}: component outside [0,1]')
    return np.asarray(value, dtype=np.float64)


def _validate_request(req):
    _keys(req, ['schema', 'source_sha256', 'derivative_sha256', 'source_domain',
                'derivative_material', 'max_samples', 'tolerances', 'samples'], 'request')
    if req['schema'] != 'af-appearance-samples/1':
        _refuse('unsupported request schema')
    for name in ('source_sha256', 'derivative_sha256'):
        v = req[name]
        if not isinstance(v, str) or len(v) != 64 or any(c not in '0123456789abcdef' for c in v):
            _refuse(f'{name}: expected lowercase sha256')
    budget = _integer(req['max_samples'], 'sample budget', 1)
    rows = req['samples']
    if budget > MAX_SAMPLES or not isinstance(rows, list) or not 1 <= len(rows) <= budget:
        _refuse('sample budget exhausted, empty, or above hard limit; no partial measurement')
    domain = req['source_domain']
    _keys(domain, ['name', 'face_ids', 'material'], 'source domain')
    if not isinstance(domain['name'], str) or not domain['name'].strip():
        _refuse('source domain needs a descriptive name')
    faces = domain['face_ids']
    if not isinstance(faces, list) or not 1 <= len(faces) <= MAX_DOMAIN_FACES:
        _refuse('source domain face list is empty or too large')
    for face in faces:
        _integer(face, 'source domain face')
    allowed_faces = set(faces)
    if len(allowed_faces) != len(faces):
        _refuse('source domain contains duplicate faces')
    _integer(domain['material'], 'source material')
    _integer(req['derivative_material'], 'derivative material')
    _keys(req['tolerances'], DIMENSIONS, 'tolerances')
    for dim in DIMENSIONS:
        _number(req['tolerances'][dim], dim, 180 if dim == 'normal_degrees' else None)
    ids = set()
    for row in rows:
        _keys(row, ['id', 'derivative_face', 'barycentric', 'source_face'], 'sample')
        if not isinstance(row['id'], str) or not row['id'] or row['id'] in ids:
            _refuse('sample IDs must be nonempty and unique')
        ids.add(row['id'])
        _integer(row['source_face'], 'source face')
        _integer(row['derivative_face'], 'derivative face')
        if row['source_face'] not in allowed_faces:
            _refuse('sample source face is outside declared source domain')
        bary = _vector(row['barycentric'], 3, 'barycentric', unit_range=True)
        if abs(float(bary.sum()) - 1) > 1e-12:
            _refuse('barycentric components must sum to one')


def _load(path, expected_sha, material_index):
    path = Path(path)
    if path.suffix.lower() != '.glb':
        _refuse('only self-contained GLB inputs are supported')
    if _file_sha(path) != expected_sha:
        _refuse('input sha256 does not match request')
    doc, binary = gltf._read_container(path)
    if _file_sha(path) != expected_sha:
        _refuse('input sha256 changed during loading')
    if (binary is None or len(doc.get('buffers', [])) != 1
            or 'uri' in doc['buffers'][0]):
        _refuse('only one embedded BIN buffer is supported; no resource fetching')
    if any(doc.get(k) for k in ('extensionsUsed', 'extensionsRequired', 'extensions',
                               'skins', 'animations')):
        _refuse('extensions, skins and animations are unsupported')
    if (type(doc.get('scene')) is not int or doc['scene'] != 0
            or len(doc.get('scenes', [])) != 1 or doc['scenes'][0].get('nodes') != [0]
            or set(doc['scenes'][0]) - {'nodes', 'name', 'extras'}):
        _refuse('one explicit default scene rooted at node 0 is required')
    nodes = doc.get('nodes', [])
    if len(nodes) != 1 or nodes[0].get('mesh') != 0:
        _refuse('one explicit root owner of mesh 0 is required')
    node = nodes[0]
    allowed_node = {'mesh', 'name', 'extras', 'translation', 'rotation', 'scale', 'matrix'}
    if set(node) - allowed_node:
        _refuse('unsupported node fields')
    for key, default in [('translation', [0, 0, 0]), ('rotation', [0, 0, 0, 1]),
                         ('scale', [1, 1, 1]), ('matrix', np.eye(4).ravel().tolist())]:
        if node.get(key, default) != default:
            _refuse('only identity transforms are supported')
    if len(doc.get('meshes', [])) != 1 or len(doc['meshes'][0].get('primitives', [])) != 1:
        _refuse('only one mesh/primitive is supported')
    mesh = doc['meshes'][0]; primitive = mesh['primitives'][0]
    if (mesh.get('weights') or primitive.get('targets') or primitive.get('extensions')
            or primitive.get('mode', 4) != 4):
        _refuse('morphs, extensions or nontriangle primitive unsupported')
    if primitive.get('material') != material_index:
        _refuse('declared material does not match primitive material')
    materials = doc.get('materials', [])
    if not 0 <= material_index < len(materials):
        _refuse('material index out of range')
    attributes = primitive.get('attributes', {})
    if set(attributes) != {'POSITION', 'NORMAL', 'TEXCOORD_0'}:
        _refuse('only POSITION, NORMAL, TEXCOORD_0 are supported')
    arrays = {}
    for semantic, kind in [('POSITION', 'VEC3'), ('NORMAL', 'VEC3'), ('TEXCOORD_0', 'VEC2')]:
        idx = attributes[semantic]
        arr = read_accessor(doc, [binary], idx, semantic)
        accessor = doc['accessors'][idx]
        if (accessor.get('componentType') != 5126 or accessor.get('type') != kind
                or accessor.get('normalized') or not len(arr) or not np.isfinite(arr).all()):
            _refuse(f'{semantic}: requires finite nonempty float32 {kind}')
        arrays[semantic] = arr
    if len({len(arr) for arr in arrays.values()}) != 1:
        _refuse('attribute counts differ')
    idx = primitive.get('indices')
    indices = read_accessor(doc, [binary], idx, 'indices')
    acc = doc['accessors'][idx]
    if (acc.get('type') != 'SCALAR' or acc.get('componentType') not in (5121, 5123, 5125)
            or acc.get('normalized') or not len(indices) or len(indices) % 3
            or indices.max() >= len(arrays['POSITION'])):
        _refuse('malformed triangle indices')
    arrays['faces'] = indices.astype(np.int64).reshape(-1, 3)
    material = materials[material_index]
    if material.get('extensions') or material.get('alphaMode', 'OPAQUE') != 'OPAQUE':
        _refuse('material extensions and nonopaque rendering unsupported')
    inventory = _texture_inventory(doc, [binary])
    if inventory['unverified']:
        _refuse('unsupported material/image inventory: ' + '; '.join(inventory['unverified']))
    pbr = material.get('pbrMetallicRoughness', {})
    if set(pbr) - {'baseColorFactor', 'metallicFactor', 'roughnessFactor',
                   'baseColorTexture', 'metallicRoughnessTexture'}:
        _refuse('unsupported PBR material field')
    factors = {'base_color': _vector(pbr.get('baseColorFactor', [1, 1, 1, 1]), 4,
                                    'base color factor', unit_range=True).tolist(),
               'metallic': _number(pbr.get('metallicFactor', 1), 'metallic factor', 1),
               'roughness': _number(pbr.get('roughnessFactor', 1), 'roughness factor', 1)}
    roles = inventory['materials'][material_index]['roles']
    signature = {'roles': roles, 'factors': factors,
                 'doubleSided': material.get('doubleSided', False),
                 'emissiveFactor': material.get('emissiveFactor', [0, 0, 0]),
                 'alphaMode': material.get('alphaMode', 'OPAQUE')}
    images = {}
    for role in ('baseColorTexture', 'metallicRoughnessTexture'):
        if role not in roles:
            continue
        info = pbr[role]; binding = roles[role]; sampler = binding['sampler']
        if binding['settings'] != {'texCoord': 0}:
            _refuse(f'{role}: only TEXCOORD_0 without texture transforms is supported')
        if (sampler['magFilter'] != 9729 or sampler['minFilter'] not in (9729, 9985, 9987)
                or sampler['wrapS'] != 10497 or sampler['wrapT'] != 10497):
            _refuse(f'{role}: unsupported or unspecified sampler; requires linear/repeat')
        texture = doc['textures'][info['index']]
        raw_sampler = doc['samplers'][texture['sampler']]
        if set(raw_sampler) - {'magFilter', 'minFilter', 'wrapS', 'wrapT', 'name', 'extras'}:
            _refuse(f'{role}: unsupported sampler fields')
        image = doc['images'][texture['source']]
        if set(image) - {'bufferView', 'mimeType', 'name', 'extras'} or 'bufferView' not in image:
            _refuse('only embedded bufferView PNG/JPEG images are supported')
        data, stride = gltf._view_bytes(doc, [binary], image['bufferView'])
        if stride:
            _refuse('strided image unsupported')
        # Pillow exposes even 16-bit/channel RGB PNGs as mode RGB, silently
        # reducing precision. Inspect IHDR before decoding under our 8-bit contract.
        if (data.startswith(b'\x89PNG\r\n\x1a\n')
                and (len(data) < 33 or data[12:16] != b'IHDR' or data[24] != 8)):
            _refuse('PNG bit depth is unsupported; requires 8 bits per channel')
        with Image.open(io.BytesIO(data)) as decoded:
            if (decoded.format not in ('PNG', 'JPEG') or decoded.mode not in ('RGB', 'RGBA')
                    or decoded.width * decoded.height > MAX_IMAGE_PIXELS
                    or image.get('mimeType') != {'PNG': 'image/png', 'JPEG': 'image/jpeg'}[decoded.format]):
                _refuse('image format, bit depth or pixel budget unsupported')
            # Pillow does not apply ICC/gamma or EXIF transforms here. glTF ignores
            # embedded color-space metadata; the texture role defines the transfer.
            pixels = np.array(decoded.convert('RGBA'), dtype=np.uint8)
        images[role] = {'pixels': pixels, 'sha256': binding['image']['sha256'],
                        'sampler': sampler}
    return {**arrays, 'images': images, 'factors': factors, 'material_identity': signature,
            'material_sha256': _digest(signature), 'path': str(path.resolve()),
            'sha256': expected_sha}


def _bilinear(image, uv, srgb):
    pixels = image['pixels']; height, width = pixels.shape[:2]
    xy = (np.asarray(uv) % 1) * [width, height] - .5
    x, y = np.floor(xy).astype(np.int64); fx, fy = xy - [x, y]
    result = np.zeros(4); texels = []
    for dx, dy, weight in [(0, 0, (1-fx)*(1-fy)), (1, 0, fx*(1-fy)),
                            (0, 1, (1-fx)*fy), (1, 1, fx*fy)]:
        px, py = int((x+dx) % width), int((y+dy) % height)
        raw = pixels[py, px]; value = raw.astype(np.float64) / 255
        if srgb:
            rgb = value[:3]
            value[:3] = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
        result += float(weight) * value
        texels.append({'xy': [px, py], 'weight': float(weight), 'rgba_u8': raw.tolist()})
    return result, {'image_sha256': image['sha256'], 'dimensions': [width, height],
                    'level': 0, 'filter': 'BILINEAR_BASE_LEVEL_ONLY',
                    'rgb_transfer': 'sRGB_DECODE_BEFORE_FILTER' if srgb else 'LINEAR',
                    'sampler': image['sampler'], 'texels': texels}


def _address(asset, face, bary):
    if face >= len(asset['faces']):
        _refuse('sample face out of range')
    ids = asset['faces'][face]
    xyz = asset['POSITION'][ids]
    if np.linalg.norm(np.cross(xyz[1] - xyz[0], xyz[2] - xyz[0])) == 0:
        _refuse('addressed triangle is geometrically degenerate')
    normals = asset['NORMAL'][ids]
    if np.any(np.abs(np.linalg.norm(normals, axis=1) - 1) > .001):
        _refuse('addressed vertex normals are not unit vectors')
    normal = np.asarray(bary) @ normals
    length = np.linalg.norm(normal)
    if length < 1e-12:
        _refuse('interpolated normal is undefined')
    uv = np.asarray(bary) @ asset['TEXCOORD_0'][ids]
    color = np.asarray(asset['factors']['base_color'])
    metallic = asset['factors']['metallic']; roughness = asset['factors']['roughness']
    textures = {}
    if 'baseColorTexture' in asset['images']:
        values, textures['baseColorTexture'] = _bilinear(asset['images']['baseColorTexture'], uv, True)
        color = color * values
    if 'metallicRoughnessTexture' in asset['images']:
        values, textures['metallicRoughnessTexture'] = _bilinear(asset['images']['metallicRoughnessTexture'], uv, False)
        roughness *= float(values[1]); metallic *= float(values[2])
    return {'face_id': face, 'vertex_ids': ids.tolist(), 'barycentric': np.asarray(bary).tolist(),
            'position': (np.asarray(bary) @ xyz).tolist(), 'uv': uv.tolist(),
            'normal': (normal / length).tolist(), 'base_color_linear': color.tolist(),
            'metallic': metallic, 'roughness': roughness, 'texture_samples': textures}


def measure(source_path, derivative_path, request: dict) -> dict:
    """Measure all requested samples or refuse; never truncate or emit full PASS.

    The source face is a caller-selected correspondence, constrained by a hashed
    source domain. Projection uses the existing exact point/triangle helper. It
    does not prove this is the nearest or anatomically correct source surface.
    Tolerances are caller-declared diagnostic comparisons, not quality policy.
    """
    _validate_request(request)
    domain = request['source_domain']
    source = _load(source_path, request['source_sha256'], domain['material'])
    derivative = source if (Path(source_path).resolve() == Path(derivative_path).resolve()
                             and request['source_sha256'] == request['derivative_sha256']
                             and domain['material'] == request['derivative_material']) else _load(
        derivative_path, request['derivative_sha256'], request['derivative_material'])
    if max(domain['face_ids']) >= len(source['faces']):
        _refuse('source domain face out of range')
    if source['material_identity'] != derivative['material_identity']:
        _refuse('source and derivative material content/bindings differ')
    rows = []
    for address in request['samples']:
        current = _address(derivative, address['derivative_face'], address['barycentric'])
        triangle = source['POSITION'][source['faces'][address['source_face']]]
        _, bary = closest_point_on_triangles(np.asarray([current['position']]), triangle[None])
        original = _address(source, address['source_face'], bary[0])
        distance = float(np.linalg.norm(np.array(current['position']) - original['position']))
        # A distance outside the caller's bound invalidates the supplied pairing,
        # rather than making a wrong source surface look like an appearance defect.
        if distance > request['tolerances']['source_distance']:
            _refuse(f"sample {address['id']}: source correspondence distance exceeds bound")
        dot = float(np.dot(original['normal'], current['normal']))
        deltas = {'base_color_linear_abs': float(np.max(np.abs(
                      np.array(original['base_color_linear']) - current['base_color_linear']))),
                  'metallic_abs': abs(original['metallic'] - current['metallic']),
                  'roughness_abs': abs(original['roughness'] - current['roughness']),
                  'normal_degrees': math.degrees(math.acos(float(np.clip(dot, -1, 1)))),
                  'source_distance': distance}
        failed = [dim for dim in DIMENSIONS if deltas[dim] > request['tolerances'][dim]]
        rows.append({'id': address['id'], 'source': original, 'derivative': current,
                     'source_distance': distance, 'deltas': deltas, 'failed_dimensions': failed})
    for loaded in (source, derivative):
        if _file_sha(loaded['path']) != loaded['sha256']:
            _refuse('input sha256 changed during measurement')
    return {'schema': 'af-appearance-measurement/1', 'acceptance_gate': False,
            'status': 'SAMPLED_MISMATCH' if any(r['failed_dimensions'] for r in rows)
                      else 'SAMPLED_WITHIN_TOLERANCES',
            'full_appearance': 'UNVERIFIED', 'unverified': list(UNVERIFIED),
            'correspondence': 'CALLER_ADDRESSED_SOURCE_TRIANGLE_PROJECTION',
            'source': {'path': source['path'], 'sha256': source['sha256']},
            'derivative': {'path': derivative['path'], 'sha256': derivative['sha256']},
            'request_sha256': _digest(request), 'source_domain': domain,
            'source_domain_sha256': _digest(domain),
            'material_identity_sha256': source['material_sha256'],
            'tolerances': request['tolerances'], 'sample_count': len(rows), 'samples': rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source'); parser.add_argument('derivative'); parser.add_argument('request')
    args = parser.parse_args(argv)
    try:
        result = measure(args.source, args.derivative, json.loads(Path(args.request).read_text('utf-8')))
    except (DccContractError, ValueError, KeyError, TypeError, IndexError, OSError) as error:
        print(json.dumps({'status': 'REFUSED', 'acceptance_gate': False,
                          'full_appearance': 'UNVERIFIED', 'reason': str(error)}))
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 1 if result['status'] == 'SAMPLED_MISMATCH' else 0


if __name__ == '__main__':
    raise SystemExit(main())
