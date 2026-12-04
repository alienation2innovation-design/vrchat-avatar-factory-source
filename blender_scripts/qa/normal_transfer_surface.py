"""Leased, two-source normal-only diagnostic; no model save/export.

Requires registered NORMAL_SURFACE_DIAGNOSTIC work, with the entire stamped job
as tools.lb_qa --source. Both GLBs and all settings are bound by that manifest.
This module never falls back to READ_ONLY or synthetic-code authority.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import sys
import zlib

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from blender_scripts.authoring import relay_source_import as importer
from factory.dcc import gltf, gltfcheck
from factory.supervisor.lease import assert_inherited_transaction

STAGE = 'normal_transfer_surface'
DERIVATION = 'NORMAL_SURFACE_DIAGNOSTIC'
SCHEMA = 'af-normal-surface-sources/1'
SELECTION = dict(node=0, mesh=0, primitive=0, material=0, texcoord=0, blender_uv='UVMap')
sha = importer.sha


class Refused(RuntimeError):
    pass


def need(condition, message):
    if not condition:
        raise Refused(message)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _pin(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def validate_parameters(p):
    need(isinstance(p, dict) and set(p) == {'source_selection', 'target_selection', 'target_to_source_gltf',
         'resolution', 'cage_extrusion', 'max_ray_distance', 'margin'}, 'exact bound bake settings required')
    need(p['target_selection'] == SELECTION, 'unsupported target primitive/material/UV selection')
    source = p['source_selection']
    need(isinstance(source, dict) and set(source) == set(SELECTION) | {'normal_image_sha256'}
         and {k: source[k] for k in SELECTION} == SELECTION and _pin(source['normal_image_sha256']),
         'exact source selection and embedded normal image hash required')
    try:
        matrix = np.asarray(p['target_to_source_gltf'], dtype=float)
    except (TypeError, ValueError) as exc:
        raise Refused('invalid registration transform') from exc
    need(matrix.shape == (4, 4) and np.isfinite(matrix).all()
         and np.array_equal(matrix[3], [0, 0, 0, 1]), 'finite affine registration required')
    linear = matrix[:3, :3]; gram = linear.T @ linear; scale2 = np.trace(gram)/3
    need(scale2 > 0 and np.isfinite(scale2) and np.linalg.det(linear) > 0
         and np.allclose(gram, np.eye(3)*scale2, rtol=1e-8, atol=1e-12*scale2),
         'registration must be a proper uniform similarity, not reflection/shear')
    size = p['resolution']
    need(type(size) is int and 64 <= size <= 4096 and size & (size-1) == 0, 'bounded power-of-two resolution required')
    for key in ('cage_extrusion', 'max_ray_distance'):
        need(type(p[key]) in (int, float) and np.isfinite(p[key]), 'finite '+key+' required')
    need(p['cage_extrusion'] >= 0 and p['max_ray_distance'] > 0, 'negative cage or unlimited ray refused')
    need(type(p['margin']) is int and p['margin'] == 0, 'diagnostic requires zero padding; no hidden miss filling')
    return p


def blender_registration(p):
    validate_parameters(p)
    frame = np.asarray(importer.FRAME, dtype=float)
    return frame @ np.asarray(p['target_to_source_gltf'], dtype=float) @ frame.T


def _resolve(root, path):
    p = Path(path)
    return p.resolve() if p.is_absolute() else (Path(root)/p).resolve()


def validate_job(job, repo_root):
    need(job.get('derivation') == DERIVATION, 'registered NORMAL_SURFACE_DIAGNOSTIC required')
    need(all(job.get(k) for k in ('action', 'lineage_id', 'operation_id', 'staging', 'receipt'))
         and (job.get('avatar_id') or job.get('product')), 'product/action/lineage/operation/output required')
    bound = job.get('construction_source')
    need(isinstance(bound, dict) and set(bound) == {'schema', 'operation', 'source', 'target'}
         and bound['schema'] == SCHEMA and bound['operation'] == 'NORMAL_ONLY_BAKE', 'two-source contract required')
    paths = []
    for role in ('source', 'target'):
        item = bound[role]
        need(isinstance(item, dict) and set(item) == {'id', 'path', 'sha256', 'objects'}
             and isinstance(item['id'], str) and item['id'] and isinstance(item['path'], str) and item['path']
             and _pin(item['sha256']) and item['objects'] == [importer.SOURCE_OBJECT], 'invalid '+role+' binding')
        paths.append(_resolve(repo_root, item['path']))
    need(paths[0] != paths[1] and bound['source']['id'] != bound['target']['id'], 'distinct source and target bindings required')
    accept = job.get('acceptance')
    need(isinstance(accept, dict) and set(accept) == {'diagnostic_only', 'normal_surface'}
         and accept['diagnostic_only'] is True, 'diagnostic-only bound settings required')
    validate_parameters(accept['normal_surface'])
    out = _resolve(repo_root, job['staging']); receipt = _resolve(repo_root, job['receipt'])
    need(receipt == out/'receipt.json', 'receipt must be staging/receipt.json')
    need(not out.exists() and not out.is_symlink(), 'fresh output directory required')
    need(all(out != p and out not in p.parents for p in paths), 'output overlaps input')
    return dict(root=out, normal=out/'normal.png', coverage=out/'coverage.json', report=out/'report.json', receipt=receipt)


def verify_attested_job(job, path):
    from factory.supervisor.attest import SOURCE_ENV
    attested = os.environ.get(SOURCE_ENV)
    path = Path(path).resolve()
    need(attested is not None and Path(attested).resolve() == path, 'launcher --source must bind the exact two-source job')
    need(json.loads(path.read_text('utf-8')) == job, 'job changed after parsing')
    return {'path': str(path), 'sha256': sha(path), 'source_kind': 'TWO_SOURCE_DIAGNOSTIC_JOB'}


def load_target(path, expected_sha256):
    """Narrow missing-normal target contract, using the existing GLB readers."""
    path = Path(path); actual = sha(path)
    need(path.suffix.lower() == '.glb' and actual == expected_sha256, 'target GLB hash mismatch')
    d, binary = gltf._read_container(path)
    need(binary is not None and len(d.get('buffers', [])) == 1 and 'uri' not in d['buffers'][0], 'embedded buffer required')
    need(not any(d.get(k) for k in ('skins', 'animations', 'cameras', 'extensionsUsed', 'extensionsRequired'))
         and not importer._extensions(d), 'static core glTF required')
    need(len(d.get('nodes', [])) == len(d.get('meshes', [])) == len(d.get('scenes', [])) == 1,
         'one identity node/mesh/scene required')
    node = d['nodes'][0]
    need(d.get('scene', 0) == 0 and d['scenes'][0].get('nodes') == [0] and node.get('mesh') == 0
         and not node.get('children') and node.get('skin') is None, 'ambiguous scene ownership')
    need(node.get('translation', [0, 0, 0]) == [0, 0, 0] and node.get('rotation', [0, 0, 0, 1]) == [0, 0, 0, 1]
         and node.get('scale', [1, 1, 1]) == [1, 1, 1]
         and node.get('matrix', np.eye(4).ravel().tolist()) == np.eye(4).ravel().tolist(), 'identity node required')
    prims = d['meshes'][0].get('primitives', [])
    need(len(prims) == 1, 'one target primitive required'); prim = prims[0]
    need(prim.get('mode', 4) == 4 and not prim.get('targets') and not d['meshes'][0].get('weights'), 'static triangles required')
    need(set(prim.get('attributes', {})) == {'POSITION', 'NORMAL', 'TEXCOORD_0'}, 'exact source attributes required')
    arrays = {}
    for role, width in (('POSITION', 3), ('NORMAL', 3), ('TEXCOORD_0', 2)):
        index = prim['attributes'][role]
        need(d['accessors'][index].get('componentType') == 5126, 'float32 attributes required')
        a = gltfcheck.read_accessor(d, [binary], index, role)
        need(a.ndim == 2 and a.shape[1] == width and len(a) > 0 and np.isfinite(a).all(), 'invalid '+role)
        arrays[role] = a.astype(np.float32)
    n = len(arrays['POSITION'])
    need(len(arrays['NORMAL']) == len(arrays['TEXCOORD_0']) == n and
         np.all(np.linalg.norm(arrays['NORMAL'].astype(float), axis=1) > 0), 'invalid normals or attribute count')
    index = gltfcheck.read_accessor(d, [binary], prim.get('indices'), 'indices').ravel()
    need(d['accessors'][prim['indices']].get('componentType') in (5121, 5123, 5125)
         and len(index) > 0 and len(index) % 3 == 0 and np.isfinite(index).all()
         and np.all(index == np.floor(index)) and np.all(index >= 0) and np.all(index < n), 'invalid indices')
    index = index.astype(np.int64).reshape(-1, 3)
    need(prim.get('material') == 0 and len(d.get('materials', [])) == 1, 'one target material required')
    mat = d['materials'][0]; pbr = mat.get('pbrMetallicRoughness', {})
    need(not any(mat.get(k) for k in ('normalTexture', 'occlusionTexture', 'emissiveTexture'))
         and mat.get('emissiveFactor', [0, 0, 0]) == [0, 0, 0]
         and mat.get('alphaMode', 'OPAQUE') == 'OPAQUE', 'target must be opaque, nonemissive and missing normal map')
    need(pbr.get('baseColorFactor', [1]*4) == [1]*4 and pbr.get('metallicFactor', 1) == 1
         and pbr.get('roughnessFactor', 1) == 1, 'unit PBR factors required')
    need(len(d.get('images', [])) == len(d.get('textures', [])) == 2, 'two embedded target textures required')
    hashes = []
    for image in d['images']:
        need('uri' not in image and 'bufferView' in image and image.get('mimeType') in ('image/png', 'image/jpeg'), 'embedded images required')
        payload, stride = gltf._view_bytes(d, [binary], image['bufferView'])
        need(not stride, 'strided image refused'); hashes.append(hashlib.sha256(payload).hexdigest())
    roles = {}
    for role, key in (('base_color', 'baseColorTexture'), ('metallic_roughness', 'metallicRoughnessTexture')):
        ref = pbr.get(key)
        need(isinstance(ref, dict) and ref.get('texCoord', 0) == 0, 'target texture UV mismatch')
        ti = ref.get('index'); need(type(ti) is int and 0 <= ti < 2, 'invalid texture index')
        texture = d['textures'][ti]; ii = texture.get('source')
        need(type(ii) is int and 0 <= ii < 2, 'invalid image index')
        if 'sampler' in texture:
            si = texture['sampler']; need(type(si) is int and 0 <= si < len(d.get('samplers', [])), 'invalid sampler')
            sampler = d['samplers'][si]
            need(sampler.get('wrapS', 10497) == sampler.get('wrapT', 10497) == 10497
                 and sampler.get('magFilter', 9729) == 9729 and sampler.get('minFilter', 9987) in (9729, 9987), 'unsupported sampler')
        roles[role] = hashes[ii]
    need(len(set(roles.values())) == 2, 'ambiguous shared target image roles')
    used, inverse = np.unique(index, return_inverse=True)
    need(sha(path) == actual, 'target changed while reading')
    return dict(path=str(path.resolve()), source_sha256=actual, document=d, positions=arrays['POSITION'],
                normals=arrays['NORMAL'], uv=arrays['TEXCOORD_0'], indices=index, used_vertices=used,
                compact_faces=inverse.reshape(-1, 3), image_hashes=hashes, material_roles=roles)


def _mask(mask):
    a = np.asarray(mask, dtype=bool)
    return {'shape': list(a.shape), 'encoding': 'zlib-base64-packbits-big-row-major',
            'data': base64.b64encode(zlib.compress(np.packbits(a.ravel()).tobytes())).decode('ascii')}


def decode_mask(item):
    need(item['encoding'] == 'zlib-base64-packbits-big-row-major', 'unknown mask encoding')
    n = int(np.prod(item['shape']))
    return np.unpackbits(np.frombuffer(zlib.decompress(base64.b64decode(item['data'])), dtype=np.uint8))[:n].reshape(item['shape']).astype(bool)


def evaluate_coverage(footprint, hits, normals):
    """Measured bake texels, not ray-to-source-triangle correspondence proof."""
    a, h, n = (np.asarray(x, dtype=np.float32) for x in (footprint, hits, normals))
    need(a.ndim == 3 and a.shape[-1] == 4 and h.shape == n.shape == a.shape, 'matching RGBA masks required')
    for image in (a, h, n):
        need(np.isfinite(image).all() and image.min() >= 0 and image.max() <= 1, 'invalid diagnostic pixels')
    need(np.max(np.ptp(a[..., :3], axis=2)) < 1e-5 and np.max(np.ptp(h[..., :3], axis=2)) < 1e-5,
         'white-hit/footprint must be grayscale')
    # Report partially filtered coverage separately. No binary expansion/filling.
    eps = .5/255
    interior = a[..., 0] >= 1-eps; partial = (a[..., 0] > eps) & ~interior
    count = int(interior.sum()); need(count > 0, 'no covered interior texels')
    hit = interior & (h[..., 0] >= 1-eps)
    miss = interior & (h[..., 0] <= eps)
    ambiguous = interior & ~(hit | miss)
    lengths = np.linalg.norm(2*n[..., :3]-1, axis=2)
    bad = hit & ((lengths < .95) | (lengths > 1.05))
    defects = bool(miss.any() or ambiguous.any() or bad.any())
    return {'schema': 'af-normal-surface-coverage/1', 'acceptance_gate': False,
            'status': 'DIAGNOSTIC_MISSES_OR_AMBIGUITY' if defects else 'DIAGNOSTIC_COVERAGE_OBSERVED',
            'sample_origin': 'LOWER_LEFT', 'shape': list(a.shape[:2]),
            'atlas_texels': int(interior.size), 'covered_interior_texels': count,
            'confirmed_hit_texels': int(hit.sum()), 'miss_texels': int(miss.sum()),
            'ambiguous_hit_texels': int(ambiguous.sum()), 'partial_footprint_texels': int(partial.sum()),
            'invalid_normal_on_hit_texels': int(bad.sum()),
            'confirmed_hit_fraction_of_interior': float(hit.sum()/count),
            'thresholds': {'near_black': eps, 'near_white': 1-eps, 'decoded_length': [.95, 1.05]},
            'correct_surface_correspondence': 'UNVERIFIED', 'padding': 'NONE',
            'masks': {key: _mask(value) for key, value in (
                ('interior', interior), ('partial_footprint', partial), ('hit', hit), ('miss', miss),
                ('ambiguous', ambiguous), ('invalid_normal_on_hit', bad))},
            'limits': ['A white ray hit can come from the wrong nearby surface or finger',
                       'Partial edge texels, overlap, subpixel islands, padding and runtime tangent parity are unverified',
                       'No miss filling, normal normalization or avatar acceptance']}


def _write(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.write('\n')


def _inputs(job, repo_root):
    bound = job['construction_source']
    source = importer.load_source(_resolve(repo_root, bound['source']['path']), bound['source']['sha256'])
    target = load_target(_resolve(repo_root, bound['target']['path']), bound['target']['sha256'])
    p = job['acceptance']['normal_surface']
    need(source['material_roles']['normal'] == p['source_selection']['normal_image_sha256'], 'embedded source normal hash mismatch')
    for item in (source, target):
        used_uv = item['uv'][item['used_vertices']]
        need(np.all((used_uv >= 0) & (used_uv <= 1)), 'diagnostic supports one non-repeating unit atlas only')
    span = float(np.ptp(source['positions'][source['used_vertices']].astype(float), axis=0).max())
    need(0 < p['max_ray_distance'] <= span and p['cage_extrusion'] <= span, 'ray/cage exceeds whole-source span')
    return source, target


def _rehash(source, target, launch):
    for item in (source, target):
        need(sha(item['path']) == item['source_sha256'], 'input GLB changed during diagnostic')
    need(sha(launch['path']) == launch['sha256'], 'bound job changed during diagnostic')


def _geometry_snapshot(obj):
    from blender_scripts.qa.relay_normal_roundtrip import _snapshot
    return _snapshot(obj)


def verify_geometry_arrays(data, snap):
    """Exact import correspondence, including the snapshot's render-UV list."""
    ids = data['used_vertices']
    need(np.array_equal(snap['positions'], importer.convert_positions(data['positions'][ids])), 'import changed positions')
    need(np.array_equal(snap['loop_vertices'], data['compact_faces'].ravel())
         and np.array_equal(snap['polygon_loop_total'], np.full(len(data['indices']), 3))
         and np.array_equal(snap['polygon_loop_start'], np.arange(len(data['indices']))*3), 'import changed triangle order')
    need(list(snap['uv_layers']) == ['UVMap'] and snap['uv_active'] == 'UVMap' and snap['uv_render'] == ['UVMap']
         and np.array_equal(snap['uv_layers']['UVMap'], importer.convert_uv(data['uv'][data['indices'].ravel()])), 'import changed UVs')
    need(np.array_equal(snap['matrix_world'], np.eye(4)), 'unexpected importer transform')


def _verify_import_geometry(obj, data):
    snap = _geometry_snapshot(obj)
    verify_geometry_arrays(data, snap)
    need(not obj.modifiers and not obj.vertex_groups and not obj.data.shape_keys and not obj.animation_data
         and obj.parent is None, 'unexpected deformation/hierarchy')
    return snap


def point_normals(data):
    # glTF splits vertices wherever NORMAL differs. Compacting only unused
    # vertices therefore preserves every corner vector without a corner layer.
    normals = importer.convert_positions(data['normals'][data['used_vertices']]).astype(float)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return normals.astype(np.float32)


def _import(bpy, data, name):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=data['path'], merge_vertices=False, import_shading='NORMALS',
                              import_pack_images=True, import_unused_materials=True, import_merge_material_slots=False)
    added = set(bpy.data.objects)-before
    need(len(added) == 1, 'import object inventory changed'); obj = added.pop()
    need(obj.type == 'MESH', 'import did not create one mesh'); obj.name = name
    _verify_import_geometry(obj, data)
    # Copy exact source NORMAL values on their native vertex domain. The
    # corner-domain representation passed Edit Mode but corrupted live normals
    # during a real Cycles bake; no geometry welding or smoothing is involved.
    mesh = obj.data; old = mesh.attributes.get('custom_normal')
    need(old is not None, 'importer provided no custom normals'); mesh.attributes.remove(old)
    layer = mesh.attributes.new(name='custom_normal', type='FLOAT_VECTOR', domain='POINT')
    need(layer.name == 'custom_normal' and layer.data_type == 'FLOAT_VECTOR' and layer.domain == 'POINT', 'full-precision normal storage unavailable')
    normals = point_normals(data)
    expected = normals[data['compact_faces'].ravel()]
    layer.data.foreach_set('vector', normals.ravel()); mesh.update()
    snap = _verify_import_geometry(obj, data)
    need(float(np.linalg.norm(snap['corner_normals'].astype(float)-expected, axis=1).max()) <= importer.NORMAL_VECTOR_TOLERANCE,
         'full-precision imported normals differ')
    need(len(mesh.materials) == 1 and mesh.materials[0] is not None
         and np.all(snap['polygon_material_index'] == 0), 'material assignment differs')
    return obj


def _material_snapshot(obj):
    """Hash originals; diagnostic graphs use distinct temporary materials."""
    materials = []
    for mat in obj.data.materials:
        need(mat is not None and mat.use_nodes, 'missing imported node material')
        nodes = []; images = []
        for node in mat.node_tree.nodes:
            row = {'name': node.name, 'type': node.type}
            for key in ('space', 'uv_map', 'interpolation', 'extension', 'mode'):
                if hasattr(node, key): row[key] = getattr(node, key)
            row['inputs'] = {}
            for socket in node.inputs:
                if hasattr(socket, 'default_value'):
                    value = socket.default_value
                    row['inputs'][socket.identifier] = list(value) if hasattr(value, '__len__') and not isinstance(value, str) else value
            if node.type == 'TEX_IMAGE' and node.image:
                img = node.image; need(img.packed_file is not None, 'unpacked imported image')
                record = {'sha256': hashlib.sha256(bytes(img.packed_file.data)).hexdigest(),
                          'colorspace': img.colorspace_settings.name, 'size': list(img.size)}
                row['image'] = record; images.append(record)
            nodes.append(row)
        materials.append({'nodes': nodes, 'images': images, 'backface_culling': mat.use_backface_culling,
                          'links': [[l.from_node.name, l.from_socket.identifier, l.to_node.name, l.to_socket.identifier] for l in mat.node_tree.links]})
    return materials


def _image(bpy, name, size, *, floating=True):
    image = bpy.data.images.new(name, width=size, height=size, alpha=True, float_buffer=floating)
    image.colorspace_settings.name = 'Non-Color'
    image.pixels.foreach_set(np.zeros(size*size*4, np.float32)); image.update()
    return image


def _bake_images(bpy, size):
    # Byte storage matches the proven PNG path. Coverage retains float precision.
    return (_image(bpy, 'NS_normal', size, floating=False),
            _image(bpy, 'NS_hits', size), _image(bpy, 'NS_footprint', size))


def verify_normal_png(path, size):
    """Check the actual saved format before a decoder can silently quantize it."""
    with Path(path).open('rb') as stream:
        header = stream.read(33)
    need(len(header) == 33 and header[:8] == b'\x89PNG\r\n\x1a\n'
         and header[8:16] == b'\x00\x00\x00\x0dIHDR', 'invalid normal PNG header')
    need(zlib.crc32(header[12:29]) == struct.unpack('>I', header[29:33])[0], 'invalid normal PNG IHDR checksum')
    width, height, depth, color, compression, filtering, interlace = struct.unpack('>IIBBBBB', header[16:29])
    need((width, height) == (size, size), 'normal PNG dimensions changed')
    need(depth == 8 and color in (2, 6), 'normal PNG must be eight-bit RGB or RGBA')
    need(compression == 0 and filtering == 0 and interlace in (0, 1), 'unsupported normal PNG encoding')
    return {'width': width, 'height': height, 'bit_depth': depth, 'color_type': color}


def _emission_material(bpy, name, image=None):
    mat = bpy.data.materials.new(name); mat.use_nodes = True
    nodes = mat.node_tree.nodes; nodes.clear()
    output = nodes.new('ShaderNodeOutputMaterial'); emit = nodes.new('ShaderNodeEmission')
    emit.inputs['Color'].default_value = (1, 1, 1, 1); emit.inputs['Strength'].default_value = 1
    mat.node_tree.links.new(emit.outputs[0], output.inputs['Surface'])
    node = None
    if image:
        node = nodes.new('ShaderNodeTexImage'); node.image = image; nodes.active = node
    return mat, node


def _pixels(image, size):
    a = np.empty(size*size*4, np.float32); image.pixels.foreach_get(a)
    return a.reshape(size, size, 4)


def _ray_diagnostic(master, low, p):
    """Independent finite face-centroid rays in the actual Blender frames."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    tree = BVHTree.FromPolygons([v.co[:] for v in master.data.vertices],
                               [list(f.vertices) for f in master.data.polygons], all_triangles=True)
    inverse_source = master.matrix_world.inverted()
    normal_frame = low.matrix_world.to_3x3().inverted().transposed()
    rows = []
    for fid in np.linspace(0, len(low.data.polygons)-1, 256, dtype=int):
        f = low.data.polygons[int(fid)]
        co = sum((low.data.vertices[i].co for i in f.vertices), Vector())/3
        no = sum((low.data.vertex_normals[i].vector for i in f.vertices), Vector()).normalized()
        origin = inverse_source @ (low.matrix_world @ (co + no*p['cage_extrusion']))
        direction = (inverse_source.to_3x3() @ (normal_frame @ -no)).normalized()
        hit, normal, face, distance = tree.ray_cast(origin, direction, p['max_ray_distance'])
        rows.append({'target_face': int(fid), 'hit_source_face': face,
                     'distance': distance, 'origin_source': list(origin),
                     'direction_source': list(direction), 'vertex_normal_length': no.length})
    return {'method': '256 deterministic face centroids; actual geometric vertex normals and object matrices',
            'hit_count': sum(r['hit_source_face'] is not None for r in rows), 'sample_count': len(rows),
            'samples': rows, 'acceptance_gate': False}


def run_blender(job, paths, source, target, launch):
    import bpy
    from mathutils import Matrix
    from blender_scripts.authoring.lb_retopo import s4_uvbake as kernel
    from blender_scripts.authoring.relay_scene_assembly import _object_snapshot
    from blender_scripts.qa.relay_normal_roundtrip import compare_snapshots
    from factory.qa.uvatlas import rasterise
    need(not bpy.data.filepath, 'fresh startup session required; no existing scene may be opened')
    need(bpy.app.debug_value != 100, 'required glTF axis conversion disabled')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene; scene.unit_settings.system = 'NONE'; scene.unit_settings.scale_length = 1
    p = job['acceptance']['normal_surface']; size = p['resolution']
    master = _import(bpy, source, 'NS_source'); low = _import(bpy, target, 'NS_target')
    importer.verify_import(source, _object_snapshot(bpy, master), face_samples=1)
    original_source_material = master.data.materials[0]; original_target_material = low.data.materials[0]
    low.matrix_world = Matrix(blender_registration(p).tolist()); bpy.context.view_layer.update()
    before = {o.name: _geometry_snapshot(o) for o in (master, low)}
    material_before = {o.name: _material_snapshot(o) for o in (master, low)}
    for obj, data in ((master, source), (low, target)):
        got = {r['sha256'] for mat in material_before[obj.name] for r in mat['images']}
        need(got == set(data['image_hashes']), 'imported image payload inventory changed')
    # Existing rasterizer is supporting evidence only, including its shared-edge
    # rounding limitations. It does not certify exact overlap-free UV topology.
    uv_counts = rasterise(importer.convert_uv(target['uv']), target['indices'], size)
    atlas = {'method': 'factory.qa.uvatlas.rasterise pixel centers, inclusive edges',
             'covered_texels': int((uv_counts > 0).sum()), 'multiply_covered_texels': int((uv_counts > 1).sum()),
             'max_triangle_coverage': int(uv_counts.max()), 'acceptance_gate': False,
             'limitation': 'Shared-edge rounding can count contacts; zero does not prove subpixel absence of overlap'}
    del uv_counts
    scene.render.engine = 'CYCLES'; scene.cycles.device = 'CPU'
    scene.render.image_settings.color_mode = 'RGBA'; scene.render.image_settings.color_depth = '8'
    bake = scene.render.bake
    bake.normal_r = 'POS_X'; bake.normal_g = 'POS_Y'; bake.normal_b = 'POS_Z'
    normal, hits, footprint = _bake_images(bpy, size)
    # NORMAL uses a separate copy of the imported target graph, preserving the
    # target shader convention exercised by the synthetic Principled control.
    normal_mat = original_target_material.copy(); normal_mat.name = 'NS_target_normal'
    normal_node = normal_mat.node_tree.nodes.new('ShaderNodeTexImage'); normal_node.image = normal
    normal_mat.node_tree.nodes.active = normal_node
    target_mat, node = _emission_material(bpy, 'NS_target_coverage', hits)
    white, _ = _emission_material(bpy, 'NS_source_hit_white')
    try:
        low.data.materials[0] = normal_mat
        depsgraph = bpy.context.evaluated_depsgraph_get()
        bake_registration = {o.name: {
            'world': [list(row) for row in o.matrix_world],
            'evaluated_world': [list(row) for row in o.evaluated_get(depsgraph).matrix_world],
            'vertices': len(o.data.vertices), 'corners': len(o.data.corner_normals),
            'bbox_local': [list(row) for row in o.bound_box],
        } for o in (master, low)}
        ray_diagnostic = _ray_diagnostic(master, low, p)
        kernel.bake_into(master, [low], {low.name: normal_node}, 'NORMAL', extrusion=p['cage_extrusion'], ray=p['max_ray_distance'], margin=0)
        master.data.materials[0] = white; low.data.materials[0] = target_mat
        bpy.context.view_layer.update()
        bpy.context.evaluated_depsgraph_get().update()
        kernel.bake_into(master, [low], {low.name: node}, 'EMIT', extrusion=p['cage_extrusion'], ray=p['max_ray_distance'], margin=0)
        node.image = footprint; bake.use_selected_to_active = False; bake.use_clear = False; bake.margin = 0
        for obj in bpy.context.view_layer.objects: obj.select_set(False)
        low.select_set(True); bpy.context.view_layer.objects.active = low
        target_mat.node_tree.nodes.active = node
        bpy.ops.object.bake(type='EMIT')
    finally:
        master.data.materials[0] = original_source_material
        low.data.materials[0] = original_target_material
        bpy.context.view_layer.update()
    preservation = {o.name: compare_snapshots(before[o.name], _geometry_snapshot(o)) for o in (master, low)}
    need(all(v['exactly_preserved'] for v in preservation.values()),
         'bake changed geometry/UV/corner normals: ' + json.dumps(preservation, sort_keys=True))
    need(material_before == {o.name: _material_snapshot(o) for o in (master, low)}, 'bake changed original material/images')
    _rehash(source, target, launch)
    need(not paths['normal'].exists(), 'normal output already exists')
    normal.filepath_raw = str(paths['normal']); normal.file_format = 'PNG'; normal.save()
    png_header = verify_normal_png(paths['normal'], size)
    reread = bpy.data.images.load(str(paths['normal']), check_existing=False); reread.colorspace_settings.name = 'Non-Color'
    coverage = evaluate_coverage(_pixels(footprint, size), _pixels(hits, size), _pixels(reread, size))
    coverage['target_atlas_raster'] = atlas
    coverage['measurement_buffers'] = {'footprint': 'in-memory float32 self-EMIT', 'hits': 'in-memory float32 selected-to-active white-EMIT',
                                       'normals': 'saved PNG reloaded as Non-Color'}
    _write(paths['coverage'], coverage)
    return {'schema': 'af-normal-surface-report/1', 'status': coverage['status'], 'acceptance_gate': False,
            'blender_version': bpy.app.version_string, 'construction_source': job['construction_source'],
            'launcher_binding': launch, 'settings': p, 'normal_convention': ['+X', '+Y', '+Z'],
            'source_scene_to_blender': importer.FRAME, 'target_registration_blender': blender_registration(p).tolist(),
            'bake_registration': bake_registration,
            'ray_diagnostic': ray_diagnostic,
            'kernel': {'path': str(Path(kernel.__file__).resolve()), 'sha256': sha(kernel.__file__), 'function': 'bake_into'},
            'geometry_uv_corner_normal_preservation': preservation, 'original_materials_sha256': _digest(material_before),
            'original_materials_unchanged': True, 'source_postflight_sha256': sha(source['path']), 'target_postflight_sha256': sha(target['path']),
            'normal': {'path': paths['normal'].name, 'sha256': sha(paths['normal']), 'png_header': png_header},
            'coverage': {'path': paths['coverage'].name, 'sha256': sha(paths['coverage'])},
            'scene_saved': False, 'candidate': None,
            'limits': coverage['limits'] + ['No corrected avatar or new normal binding; PNG is diagnostic only',
                      'Registration, ray reach and correct source surface require independent live review',
                      'Source NORMAL attribute restoration uses verified full-precision importer storage; no smoothing',
                      'No Unity/VRChat shader parity, mechanics, visual approval or human-test readiness']}


def run(job, job_path, *, repo_root=REPO):
    holder = assert_inherited_transaction(STAGE)
    launch = verify_attested_job(job, job_path)
    from tools.lb_qa import require_product_authority
    authority = require_product_authority(STAGE, (), repo_root=repo_root,
        product=job.get('avatar_id') or job.get('product'), job=job)
    need(authority is not None, 'registered two-source product writer required')
    paths = validate_job(job, repo_root)
    source, target = _inputs(job, repo_root)
    launch['inherited_lease_holder'] = holder
    paths['root'].mkdir(parents=True, exist_ok=False)
    try:
        report = run_blender(job, paths, source, target, launch)
        _rehash(source, target, launch)
        _write(paths['report'], report)
        receipt = {'schema': 'af-normal-surface-receipt/1', 'operation_id': job['operation_id'],
                   'action': job['action'], 'lineage_id': job['lineage_id'], 'derivation': DERIVATION,
                   'construction_source': job['construction_source'], 'acceptance': job['acceptance'],
                   'job': {'path': launch['path'], 'sha256': launch['sha256']},
                   'outputs': {key: {'path': paths[key].name, 'sha256': sha(paths[key])} for key in ('normal', 'coverage', 'report')},
                   'status': report['status'], 'acceptance_gate': False, 'candidate': None, 'scene_saved': False}
        _write(paths['receipt'], receipt)
    except Exception as exc:
        _write(paths['root']/'error.json', {'status': 'DIAGNOSTIC_ERROR', 'acceptance_gate': False,
                                          'error_type': type(exc).__name__, 'error': str(exc)})
        raise
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--job', type=Path, required=True)
    args = parser.parse_args(argv)
    receipt = run(json.loads(args.job.read_text('utf-8')), args.job)
    print(json.dumps({'status': receipt['status'], 'acceptance_gate': False, 'scene_saved': False}))


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else None)
