"""Read-only Relay append receipt audit; never launches or imports Blender.

Writes only checked.json beside this script. Array fingerprints are checked
between the stage's records, not independently extracted from the .blend.
"""
from datetime import datetime
from pathlib import Path
import hashlib
import json
import sys

ROOT = Path('C:/Projects/vrchat-avatar-factory')
NAMESPACE = ROOT / '.local/relay-scene-assembly-20261003'
OUTPUT = ROOT / 'builds/_work/relay-v1/relay-source-scene-assembly-20261003T222211Z'
ATTEST = ROOT / 'builds/_attest/lb_qa/relay_scene_assembly/20261003T222213Z'
sys.path.insert(0, str(ROOT))

from factory.avatar import project as P
from factory.qa import sourcegate
from factory.supervisor import attest
from factory.dcc import gltf, gltfcheck


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    data = Path(path).read_bytes()
    encoding = 'utf-16' if data[:2] in (b'\xff\xfe', b'\xfe\xff') else 'utf-8-sig'
    return json.loads(data.decode(encoding))


def record(path, expected=None):
    path = Path(path).resolve()
    digest = sha(path)
    if expected is not None:
        assert digest == expected, (str(path), digest, expected)
    return {'path': path.relative_to(ROOT).as_posix(), 'sha256': digest,
            'bytes': path.stat().st_size}


def path_for(pin, base=ROOT):
    path = Path(pin['path'])
    return path if path.is_absolute() else base / path


job = read(NAMESPACE / 'job.json')
launch = read(NAMESPACE / 'launch.json')
receipt = read(OUTPUT / 'receipt.json')
report = read(OUTPUT / 'assembly.json')
parent_path = ATTEST / 'relay_scene_assembly.parent-attestation.json'
child_path = ATTEST / 'relay_scene_assembly.child-attestation.json'
parent, child = read(parent_path), read(child_path)
derived = attest.verify_paths(parent_path, child_path)
assert derived['transaction_attestation'] == 'PASS', derived
assert derived['lease_held_across_subprocess'] is True
assert derived['correlated'] is True
assert parent['child_returncode'] == 0
assert parent['spawned_child_pid'] == child['child_pid'] == 36288
assert derived['run_id'] == launch['run_id'] == '20261003T222213Z'
assert derived == launch['attestation']
assert launch['returncode'] == launch['stage_returncode'] == 0
assert launch['stage_outcome'] == 'PASS'
started = datetime.fromisoformat(parent['started_utc'].replace('Z', '+00:00')).timestamp()
problems = sourcegate.postflight(job, receipt, OUTPUT, started=started)
assert not problems, problems
assert launch['source_postflight'] == {'verdict': 'PASS', 'problems': []}

project = P.load_project(ROOT, 'relay')
live = P.work_request(project, job['action'], repo_root=ROOT)
assert P.canonical_work(job, repo_root=ROOT) == P.canonical_work(live, repo_root=ROOT)
assert report['construction_source'] == job['construction_source']
assert report['product'] == job['product'] == job['avatar_id'] == 'relay'
assert report['lineage_id'] == job['lineage_id'] == 'relay-v1'
assert report['saved_reload_verified'] is True
assert report['status'] == receipt['status'] == 'DIAGNOSTIC_SCENE_ONLY'
assert report['acceptance_gate'] is receipt['acceptance_gate'] is False
assert report['operation'] == receipt['operation'] == 'APPEND_IDENTITY'

artifacts = {
    'job': record(NAMESPACE / 'job.json'), 'launch': record(NAMESPACE / 'launch.json'),
    'candidate': record(path_for(receipt['candidate'], OUTPUT), receipt['candidate']['sha256']),
    'assembly_report': record(OUTPUT / 'assembly.json'), 'receipt': record(OUTPUT / 'receipt.json'),
    'parent_attestation': record(parent_path), 'child_attestation': record(child_path),
}
inputs = {}
for inp in job['construction_source']['inputs']:
    sid, obj = inp['id'], inp['objects'][0]
    pins = {'raw': record(path_for(inp), inp['sha256'])}
    for role in ('scene', 'report', 'proof', 'receipt'):
        pin = inp['prepared'][role]
        pins[role] = record(path_for(pin), pin['sha256'])
    entry = receipt['sources'][sid][obj]
    proof_path = path_for(entry['proof'], OUTPUT)
    pins['append_proof'] = record(proof_path, entry['proof']['sha256'])
    proof = read(proof_path)
    assert proof['candidate'] == receipt['candidate']
    assert proof['input'] == inp and proof['source_id'] == sid and proof['source_object'] == obj
    before, after = proof['append_preservation']['before'], proof['append_preservation']['after']
    assert before == after == report['before'][sid] == report['after'][sid]
    assert P._identity(inp['transform']) and P._identity(after['matrix_world'])
    measurement = proof['measurement']
    assert measurement['candidate_object'] == inp['output_object']
    assert measurement['candidate_vertex_count'] == after['vertex_count']
    assert len(measurement['source_face_ids']) == after['triangle_count']
    assert measurement['source_face_ids'] == list(range(after['triangle_count']))
    assert after['vertex_groups'] == after['shape_keys'] == 0
    assert after['modifiers'] == [] and after['animation'] is False
    stats = {}
    for direction in ('candidate_to_source', 'source_to_candidate'):
        values = measurement['samples'][direction + '_mm']
        assert values and min(values) == max(values) == 0
        stats[direction] = {'count': len(values), 'min_mm': min(values), 'max_mm': max(values)}
        assert entry['summary'][direction]['n'] == len(values)
    doc, binary = gltf._read_container(path_for(inp))
    primitive = doc['meshes'][0]['primitives'][0]
    indices = gltfcheck.read_accessor(doc, [binary], primitive['indices'], 'indices')
    assert int(indices.size // 3) == after['triangle_count']
    images = []
    for image in doc['images']:
        payload, stride = gltf._view_bytes(doc, [binary], image['bufferView'])
        assert not stride
        images.append(hashlib.sha256(payload).hexdigest())
    assert images == measurement['preservation']['packed_images_sha256']
    inputs[sid] = {'artifacts': pins, 'source_object': obj, 'output_object': inp['output_object'],
                   'before_after_records_equal': True, 'recorded_snapshot': after,
                   'raw_source_triangle_count_recomputed': int(indices.size // 3),
                   'embedded_source_image_bytes_rehashed': images,
                   'preservation': measurement['preservation'], 'distance_samples': stats}

expected_objects = [i['output_object'] for i in job['construction_source']['inputs']]
assert receipt['output_objects'] == expected_objects
results = {
    'schema': 'af-independent-diagnostic-assembly-record-review/1',
    'status': 'BOUND_RECORDS_AND_SOURCE_POSTFLIGHT_PASS', 'acceptance_gate': False,
    'artifacts': artifacts, 'inputs': inputs,
    'current_project_binding_matches': True, 'work_digest': P.work_digest(live, repo_root=ROOT),
    'source_postflight_problems': problems, 'attestation_derived_again': derived,
    'child_returncode': parent['child_returncode'], 'recorded_saved_reload_verified': report['saved_reload_verified'],
    'recorded_output_objects': expected_objects,
    'triangle_total': sum(i['recorded_snapshot']['triangle_count'] for i in inputs.values()),
    'review_code': {p: record(ROOT / p) for p in (
        'factory/avatar/project.py', 'factory/qa/sourcegate.py', 'factory/supervisor/attest.py',
        'blender_scripts/authoring/relay_scene_assembly.py')},
    'limitations': [
        'No independent extraction of geometry, UVs, normals or materials from the .blend in this review.',
        'Before/after array hashes and save/reopen result are stage measurements whose recorded consistency was checked.',
        'Attestation proves correlated historical launch ownership, not a currently held lease or source hash by itself.',
        'Two identity-appended source frames; donor not fitted, resized, mirrored or attached.',
        'No visual approval, anatomy, rigging, motion, Unity, runtime or triangle-budget readiness claim.'
    ]
}
destination = Path(__file__).resolve().parent / 'checked.json'
destination.write_text(json.dumps(results, indent=2, allow_nan=False) + '\n', encoding='utf-8')
print(json.dumps({'status': results['status'], 'candidate': artifacts['candidate'],
                  'triangle_total': results['triangle_total'], 'sources': list(inputs),
                  'source_postflight': problems, 'attestation': derived['transaction_attestation'],
                  'child_returncode': results['child_returncode'], 'report': str(destination)}, indent=2))
