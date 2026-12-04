"""Append two verified preparation scenes without fitting or altering either mesh.

Run only through tools.lb_qa with a registered DIAGNOSTIC_SCENE_ASSEMBLY job.
The output is a source-frame diagnostic scene, never an attached/rigged avatar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import sys as _sr_sys
from pathlib import Path as _SRPath
_SR_REPO = _SRPath(__file__).resolve().parents[2]
if str(_SR_REPO) not in _sr_sys.path:
    _sr_sys.path.insert(0, str(_SR_REPO))
from blender_scripts.authoring import stage_report as _sr_stage_report  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from factory.supervisor.lease import assert_inherited_transaction
from blender_scripts.authoring import relay_source_import as source_import

STAGE = 'relay_scene_assembly'
need = source_import.need
sha = source_import.sha
write_json = source_import._write


def preservation_snapshot(snapshot):
    """Content identity excludes names Blender must disambiguate on append."""
    material = {key: snapshot[key] for key in (
        'image_colorspaces', 'material_roles', 'material_routes', 'normal_strength',
        'backface_culling', 'uv_layer_name', 'uv_active_name', 'uv_render_name', 'normal_uv_map')}
    material['image_hashes'] = sorted(snapshot['image_hashes'])
    material['material_indices'] = source_import.array_hash(np.asarray(snapshot['material_indices'], '<i4'))
    hashes = {out: source_import.array_hash(np.asarray(snapshot[key], dtype)) for out, key, dtype in (
        ('positions', 'positions', '<f4'), ('triangle_indices', 'faces', '<i8'),
        ('loop_uv', 'loop_uv', '<f4'), ('corner_normals', 'loop_normals', '<f4'))}
    hashes['materials'] = hashlib.sha256(json.dumps(material, sort_keys=True, separators=(',', ':'),
                                                    allow_nan=False).encode()).hexdigest()
    return dict(**hashes, vertex_count=len(snapshot['positions']), triangle_count=len(snapshot['faces']),
                matrix_world=np.asarray(snapshot['matrix_world']).tolist(),
                **{k: snapshot[k] for k in ('modifiers', 'vertex_groups', 'shape_keys', 'animation')})


def output_paths(job, source_ids):
    need(len(source_ids) == 2 and len(set(source_ids)) == 2
         and all(isinstance(s, str) and re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', s) for s in source_ids),
         'exactly two distinct safe source IDs required')
    need(job.get('staging') and job.get('receipt'), 'staging and receipt required')
    root = Path(job['staging']).resolve(); receipt = Path(job['receipt']).resolve()
    need(receipt.parent == root, 'receipt must be directly inside staging')
    paths = dict(candidate=root/'diagnostic-scene.blend', report=root/'assembly.json', receipt=receipt,
                 proofs={sid: root/(sid+'-append.json') for sid in source_ids})
    all_paths = [paths['candidate'], paths['report'], paths['receipt'], *paths['proofs'].values()]
    need(len(set(all_paths)) == len(all_paths), 'output artifact paths collide')
    need(all(not p.exists() for p in all_paths), 'output artifact already exists')
    return paths


def _resolve(root, path):
    p = Path(path)
    return p if p.is_absolute() else Path(root)/p


def _rehash_inputs(inputs, repo_root):
    for item in inputs:
        for pin in [item, *(item['prepared'][key] for key in ('scene', 'report', 'proof', 'receipt'))]:
            need(sha(_resolve(repo_root, pin['path'])) == pin['sha256'], 'input changed: '+pin['path'])


def _object_snapshot(bpy, obj):
    # The original verifier intentionally requires one object and its own images.
    # This view is over actual Blender data, not a replacement mesh or renderer.
    images = {}
    for material in obj.data.materials:
        need(material is not None and material.use_nodes, 'missing source material')
        for node in material.node_tree.nodes:
            if node.type == 'TEX_IMAGE' and node.image is not None:
                images[node.image.name] = node.image
    scoped = SimpleNamespace(data=SimpleNamespace(objects=[obj], images=list(images.values())))
    return source_import._snapshot(scoped)


def _measure_assembly(bpy, inputs, sources, samples):
    names = {item['output_object'] for item in inputs}
    need({o.name for o in bpy.data.objects} == names
         and {o.name for o in bpy.context.scene.objects} == names,
         'assembly contains missing or extra objects')
    need(all(o.type == 'MESH' and o.parent is None and o.library is None for o in bpy.data.objects),
         'assembly contains unsupported hierarchy or linked objects')
    expected_images = sorted(h for src in sources.values() for h in src['image_hashes'])
    need(all(img.packed_file is not None for img in bpy.data.images), 'unpacked image in assembly')
    actual_images = sorted(hashlib.sha256(bytes(img.packed_file.data)).hexdigest() for img in bpy.data.images)
    need(actual_images == expected_images, 'assembly image inventory differs')
    rows = {}; fingerprints = {}
    for item in inputs:
        sid = item['id']; snap = _object_snapshot(bpy, bpy.data.objects[item['output_object']])
        rows[sid] = source_import.verify_import(sources[sid], snap, face_samples=samples)
        fingerprints[sid] = preservation_snapshot(snap)
    return rows, fingerprints


def _write_evidence(job, inputs, paths, rows, before, after):
    binding = {'path': paths['candidate'].name, 'sha256': sha(paths['candidate'])}
    sources = {}
    for item in inputs:
        sid = item['id']; row = rows[sid]; raw_object = item['objects'][0]
        proof = dict(schema='af-diagnostic-append-proof/1', operation_id=job['operation_id'],
                     action=job['action'], candidate=binding, input=item, source_id=sid,
                     source_object=raw_object, measurement=row,
                     append_preservation={'before': before[sid], 'after': after[sid]},
                     status='DIAGNOSTIC_SCENE_ONLY', acceptance_gate=False)
        write_json(paths['proofs'][sid], proof)
        summary = {}
        for direction in ('candidate_to_source', 'source_to_candidate'):
            values = np.asarray(row['samples'][direction+'_mm'])
            summary[direction] = dict(p50_mm=float(np.percentile(values, 50)),
                                      p99_mm=float(np.percentile(values, 99)),
                                      max_mm=float(values.max()), n=len(values))
        sources[sid] = {raw_object: {'proof': {'path': paths['proofs'][sid].name,
                                              'sha256': sha(paths['proofs'][sid])}, 'summary': summary}}
    receipt = dict(schema='af-diagnostic-assembly-receipt/1', operation_id=job['operation_id'],
                   action=job['action'], candidate=binding, sources=sources,
                   output_objects=[item['output_object'] for item in inputs], operation='APPEND_IDENTITY',
                   status='DIAGNOSTIC_SCENE_ONLY', acceptance_gate=False)
    write_json(paths['receipt'], receipt)
    return receipt


def run(job, *, repo_root=REPO):
    assert_inherited_transaction(STAGE)
    from tools.lb_qa import require_product_authority
    product = job.get('avatar_id') or job.get('product')
    authority = require_product_authority(STAGE, (), repo_root=repo_root, product=product, job=job)
    need(authority is not None, 'registered product and live writer required')
    bound = job.get('construction_source', {})
    need(job.get('derivation') == 'DIAGNOSTIC_SCENE_ASSEMBLY'
         and bound.get('schema') == 'af-diagnostic-scene-sources/1'
         and bound.get('operation') == 'APPEND_IDENTITY', 'unsupported assembly operation')
    inputs = bound.get('inputs', [])
    paths = output_paths(job, [item['id'] for item in inputs])
    need(all(item['objects'] == [source_import.SOURCE_OBJECT]
             and item['transform'] == np.eye(4).tolist() for item in inputs),
         'only one exact source primitive per identity append supported')
    need(len({item['output_object'] for item in inputs}) == 2, 'output object names collide')
    _rehash_inputs(inputs, repo_root)
    sources = {item['id']: source_import.load_source(_resolve(repo_root, item['path']), item['sha256'])
               for item in inputs}
    samples = job['acceptance']['correspondence']['min_face_interior_samples']
    import bpy
    before = {}
    for item in inputs:
        bpy.ops.wm.open_mainfile(filepath=str(_resolve(repo_root, item['prepared']['scene']['path'])), load_ui=False)
        snap = source_import._snapshot(bpy)
        need(snap['object'] == item['input_object'], 'prepared object name differs')
        source_import.verify_import(sources[item['id']], snap, face_samples=samples)
        before[item['id']] = preservation_snapshot(snap)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.scene.unit_settings.system = 'METRIC'
    bpy.context.scene.unit_settings.scale_length = 1.
    for item in inputs:
        scene_path = _resolve(repo_root, item['prepared']['scene']['path'])
        with bpy.data.libraries.load(str(scene_path), link=False) as (available, loaded):
            need(available.objects == [item['input_object']], 'input scene object inventory differs')
            loaded.objects = [item['input_object']]
        obj = loaded.objects[0]
        need(obj is not None, 'source object append failed')
        obj.name = item['output_object']
        need(obj.name == item['output_object'], 'output object rename differs')
        bpy.context.scene.collection.objects.link(obj)
    rows, after = _measure_assembly(bpy, inputs, sources, samples)
    need(before == after, 'append changed source scene content')
    _rehash_inputs(inputs, repo_root)
    paths['candidate'].parent.mkdir(parents=True, exist_ok=True)
    need(not paths['candidate'].exists(), 'candidate already exists')
    bpy.ops.wm.save_as_mainfile(filepath=str(paths['candidate']), check_existing=False)
    _sr_stage_report.write_stage_report(_SRPath(str(paths['candidate'])), stage='relay_scene_assembly')
    bpy.ops.wm.open_mainfile(filepath=str(paths['candidate']), load_ui=False)
    reloaded_rows, reloaded = _measure_assembly(bpy, inputs, sources, samples)
    need(after == reloaded and rows == reloaded_rows, 'saved/reopened assembly differs')
    _rehash_inputs(inputs, repo_root)
    report = dict(schema='af-relay-diagnostic-assembly/1', product=product, lineage_id=job['lineage_id'],
                  operation='APPEND_IDENTITY', construction_source=bound,
                  blender_version=bpy.app.version_string, saved_reload_verified=True,
                  before=before, after=reloaded, status='DIAGNOSTIC_SCENE_ONLY', acceptance_gate=False,
                  limitations=['Two original source frames; donor is neither sized nor attached',
                               'No cuts, rig, weights, mouth, eyes, poses or runtime features',
                               'No triangle-budget or visual acceptance; high-resolution preparation only'])
    write_json(paths['report'], report)
    receipt = _write_evidence(job, inputs, paths, rows, before, reloaded)
    from factory.qa.sourcegate import postflight
    problems = postflight({**job, 'repo_root': str(repo_root)}, receipt, paths['candidate'].parent)
    need(not problems, 'source assembly postflight refused: '+repr(problems))
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(); parser.add_argument('--job', required=True)
    args = parser.parse_args(argv)
    return run(json.loads(Path(args.job).read_text('utf-8')))


if __name__ == '__main__':
    main(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
