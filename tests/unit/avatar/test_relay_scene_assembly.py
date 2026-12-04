"""Host controls; only an actual leased Blender execution proves scene assembly."""
import copy
import importlib
from pathlib import Path

import numpy as np
import pytest


def stage():
    return importlib.import_module('blender_scripts.authoring.relay_scene_assembly')


def snapshot():
    return dict(positions=np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
                faces=np.array([[0, 1, 2]], dtype=np.int64), loop_uv=np.zeros((3, 2), np.float32),
                loop_normals=np.tile([0., 0., 1.], (3, 1)).astype(np.float32),
                material_indices=np.zeros(1, dtype=np.int32), image_hashes=['a'*64],
                image_colorspaces={'a'*64: 'sRGB'}, material_roles={'base_color': 'a'*64},
                material_routes={'base_color': 'TEX_IMAGE.Color'}, normal_strength=1.,
                backface_culling=False, uv_layer_name='UVMap', uv_active_name='UVMap',
                uv_render_name='UVMap', normal_uv_map='UVMap', matrix_world=np.eye(4),
                modifiers=[], vertex_groups=0, shape_keys=0, animation=False,
                object='Mesh_0', mesh='Mesh_0', material={'name': 'Material'})


def test_fingerprint_allows_only_datablock_rename():
    m=stage(); before=snapshot(); after=copy.deepcopy(before)
    after.update(object='Relay_body', mesh='Mesh_0.001', material={'name': 'Material.001'})
    assert m.preservation_snapshot(before)==m.preservation_snapshot(after)


@pytest.mark.parametrize('field', ['positions', 'faces', 'loop_uv', 'loop_normals',
                                  'material_roles', 'image_colorspaces', 'matrix_world',
                                  'modifiers', 'shape_keys'])
def test_fingerprint_detects_geometry_shading_and_mechanics_changes(field):
    m=stage(); before=snapshot(); after=copy.deepcopy(before)
    if field in ('positions','faces','loop_uv','loop_normals','matrix_world'):
        after[field].flat[0]+=1
    elif field in ('material_roles','image_colorspaces'):
        after[field][next(iter(after[field]))]='changed'
    elif field=='modifiers': after[field]=['ARMATURE']
    else: after[field]=1
    assert m.preservation_snapshot(before)!=m.preservation_snapshot(after)


def test_output_inventory_is_fresh_scoped_and_source_qualified(tmp_path):
    m=stage(); job={'staging':str(tmp_path/'new'), 'receipt':str(tmp_path/'new'/'receipt.json')}
    paths=m.output_paths(job, ['body','donor'])
    assert set(paths['proofs'])=={'body','donor'}
    assert len({paths['candidate'],paths['report'],paths['receipt'],*paths['proofs'].values()})==5
    paths['candidate'].parent.mkdir(); paths['candidate'].write_bytes(b'preserve')
    with pytest.raises(RuntimeError,match='exists'): m.output_paths(job,['body','donor'])
    assert paths['candidate'].read_bytes()==b'preserve'


@pytest.mark.parametrize('ids', [['body','body'], ['body','../donor'], ['body']])
def test_invalid_source_inventory_refuses(tmp_path,ids):
    m=stage(); job={'staging':str(tmp_path), 'receipt':str(tmp_path/'receipt.json')}
    with pytest.raises(RuntimeError): m.output_paths(job,ids)


def test_output_receipt_cannot_escape_or_alias_artifact(tmp_path):
    m=stage()
    for receipt in (tmp_path/'elsewhere.json',tmp_path/'new'/'diagnostic-scene.blend'):
        with pytest.raises(RuntimeError):
            m.output_paths({'staging':str(tmp_path/'new'),'receipt':str(receipt)},['body','donor'])


def test_run_requires_actual_transaction_before_loading_bpy(monkeypatch):
    m=stage(); monkeypatch.delenv('AF_BLENDER_TRANSACTION',raising=False)
    from factory.supervisor.lease import LeaseError
    with pytest.raises(LeaseError): m.run({},repo_root=Path('.'))
