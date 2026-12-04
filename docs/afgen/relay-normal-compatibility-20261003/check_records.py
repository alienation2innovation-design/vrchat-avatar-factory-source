"""Read-only record verification; no Blender import/launch or model writes.

With --write, write checked.json beside this script. Array digests are compared
between the recorded snapshots; they are not re-extracted from the .blend.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


PINS = {
    'source': ('builds/_work/relay-v1/relay-source-scene-assembly-20261003T222211Z/diagnostic-scene.blend',
               '986f6ea1720664466d614f732293045e483753d071423ab93272f550977f7933'),
    'report': ('.local/relay-normal-compatibility-20261003/assembly-roundtrip-01/normal-roundtrip.json',
               '501068dca8aed302190cfdaa765d96b91bf5b2a13f4786fec532e97999ed23f6'),
    'parent': ('builds/_attest/lb_qa/relay_normal_roundtrip/20261003T223622Z/relay_normal_roundtrip.parent-attestation.json',
               'e3eac60ffd6499fac61466fc1773b2aad084098b581d6b3fa092cb08359b911e'),
    'child': ('builds/_attest/lb_qa/relay_normal_roundtrip/20261003T223622Z/relay_normal_roundtrip.child-attestation.json',
              '214950a5e22b2f8175e4812c6a216a5dce687f40172bb5591347c7b8ec308a3e'),
    'reviewed_stage': ('blender_scripts/qa/relay_normal_roundtrip.py',
                       'c7e20247c17266e829865f4aab2f0e0aafaedf586658ca4bdfbbdf247b93a23b'),
}
EXPECTED = {
    'Relay_body_source': {'vertices': 499536, 'loops': 2790528, 'polygons': 930176, 'uv_layers': 1},
    'Relay_hand_source': {'vertices': 85094, 'loops': 451980, 'polygons': 150660, 'uv_layers': 1},
}
ARRAYS = {'positions', 'loop_vertices', 'polygon_loop_start', 'polygon_loop_total',
          'polygon_material_index', 'polygon_use_smooth', 'corner_normals', 'matrix_world'}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def check(root):
    sys.path.insert(0, str(root))
    from factory.supervisor import attest
    bindings = {}
    for name, (relative, expected) in PINS.items():
        path = root / relative
        actual = sha(path)
        assert actual == expected, (name, actual, expected)
        bindings[name] = {'path': relative, 'sha256': actual, 'bytes': path.stat().st_size}
    report = json.loads((root / PINS['report'][0]).read_text(encoding='utf-8'))
    parent = json.loads((root / PINS['parent'][0]).read_text(encoding='utf-8'))
    child = json.loads((root / PINS['child'][0]).read_text(encoding='utf-8'))
    source = root / PINS['source'][0]
    for recorded in (report['source'], parent, child):
        field = 'path' if recorded is report['source'] else 'source_path'
        assert Path(recorded[field]).resolve() == source.resolve()
        field = 'sha256' if recorded is report['source'] else 'source_sha256'
        assert recorded[field] == PINS['source'][1]
    assert report['source_sha256_after'] == PINS['source'][1]
    assert report['source_bytes_unchanged'] is True
    assert report['all_operations_preserved'] is True
    assert report['status'] == 'EXACT_COMPATIBILITY_PRESERVED'
    assert report['acceptance_gate'] is False
    assert report['blender_version_tuple'] == [4, 5, 12]
    assert report['requested_objects'] == list(EXPECTED)
    assert report['bmesh_options'] == {'face_normals': False, 'vertex_normals': False, 'use_shape_key': False}
    assert set(report['operations']) == {'edit_mode_roundtrip', 'bmesh_roundtrip'}
    baselines, trials = {}, {}
    for operation, result in report['operations'].items():
        assert result['status'] == 'PRESERVED'
        assert result['reloaded_original'] is True
        assert set(result['objects']) == set(EXPECTED)
        trials[operation] = {'status': result['status'], 'reloaded_original': True, 'objects': {}}
        for name, entry in result['objects'].items():
            before, after = entry['before'], entry['after']
            assert before == after == result['before'][name]
            assert before['counts'] == EXPECTED[name]
            assert set(before['arrays_sha256']) == ARRAYS
            assert set(before['uv_sha256']) == {'UVMap'}
            assert before['uv_active'] == 'UVMap' and before['uv_render'] == ['UVMap']
            assert before['has_custom_normals'] is True
            assert before['custom_normal'] == {
                'name': 'custom_normal', 'type': 'FLOAT_VECTOR', 'domain': 'CORNER',
                'length': EXPECTED[name]['loops'],
            }
            assert set(entry['array_equality']) == ARRAYS
            assert all(value is True for value in entry['array_equality'].values())
            for key in ('uv_preserved', 'geometry_preserved', 'normal_vectors_preserved',
                        'normal_storage_preserved', 'exactly_preserved'):
                assert entry[key] is True
            assert entry['normal_delta'] == {
                'comparable': True, 'max_vector_error': 0.0, 'p99_vector_error': 0.0,
                'changed_corners': 0, 'corners_over_2e4': 0,
            }
            if name in baselines:
                assert before == baselines[name]
            else:
                baselines[name] = before
            trials[operation]['objects'][name] = {
                'all_recorded_arrays_and_storage_equal': True,
                'normal_delta': entry['normal_delta'],
            }
    verified = attest.verify_paths(root / PINS['parent'][0], root / PINS['child'][0])
    assert verified['transaction_attestation'] == 'PASS'
    assert verified['correlated'] is True and verified['lease_held_across_subprocess'] is True
    assert verified['stage_returncode'] == 0
    assert verified['run_id'] == '20261003T223622Z'
    assert verified['source_sha256'] == PINS['source'][1]
    verification = {k: verified[k] for k in (
        'transaction_attestation', 'correlated', 'lease_held_across_subprocess',
        'launcher_pid', 'blender_pid', 'run_id', 'source_sha256', 'stage_returncode', 'problems')}
    return {
        'schema': 'af-relay-normal-compatibility-record-review/1',
        'reviewer': 'Codex relay_identity_support',
        'bindings': bindings,
        'record_review': 'PASS',
        'blender_version_reported': report['blender_version'],
        'run_started_utc': parent['started_utc'],
        'run_finished_utc': parent['finished_utc'],
        'attestation_rederived': verification,
        'attestation_verifier_current_sha256': sha(Path(attest.__file__)),
        'shared_before_after_snapshots': baselines,
        'operations': trials,
        'source_bytes_rehashed_match': True,
        'independent_blend_array_extraction': False,
        'reviewed_stage_is_current_bytes_not_historical_execution_hash_attestation': True,
        'acceptance_gate': False,
        'limitations': [
            'Array hashes and zero deltas are stage measurements, checked for record consistency only.',
            'No editing operation beyond the two no-op conversions was exercised.',
            'No rig, deformation, material appearance, export, Unity or VRChat runtime proof.',
            'No saved derivative or new human approval; source assembly remains diagnostic.',
        ],
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('C:/Projects/vrchat-avatar-factory'))
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    checked = check(args.root.resolve())
    if args.write:
        Path(__file__).with_name('checked.json').write_text(json.dumps(checked, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'record_review': checked['record_review'],
                      'attestation': checked['attestation_rederived'],
                      'independent_blend_array_extraction': False}, indent=2))
