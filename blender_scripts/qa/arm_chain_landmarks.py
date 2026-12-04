"""Read exact model depths, arm matrices and local weights before authoring."""
import sys
import json
import hashlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main():
    from factory.supervisor.lease import assert_inherited_transaction
    assert_inherited_transaction('arm_chain_landmarks')
    import bpy
    import numpy as np
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from blender_scripts.authoring.limb.elbow_relocate import _weights, _world_points, _mesh_digest
    args = sys.argv[sys.argv.index('--') + 1:]
    a = dict(zip(args[::2], args[1::2]))
    source, target, out = (Path(a[k]) for k in ('--source', '--targets', '--out'))
    if out.exists():
        raise FileExistsError(out)
    spec = json.loads(target.read_text())
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest != spec['source_sha256']:
        raise ValueError('Source hash mismatch')
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    body = bpy.data.objects['Beeruz_Body']
    pts = _world_points(body)
    names, weights = _weights(body)
    tree = BVHTree.FromPolygons(pts.tolist(), [list(p.vertices) for p in body.data.polygons])

    def depth(cursor):
        x, y, z = cursor
        front = tree.ray_cast(Vector((x, -2, z)), Vector((0, 1, 0)), 4)[0]
        back = tree.ray_cast(Vector((x, 2, z)), Vector((0, -1, 0)), 4)[0]
        if front is None or back is None or back.y <= front.y or abs(front.y-y) > .005:
            raise ValueError('Surface selection does not match the exact source')
        return {'centre_world_m': [x, (front.y+back.y)/2, z],
                'front_back_y_m': [front.y, back.y], 'cursor_residual_mm': abs(front.y-y)*1000}

    rec = {'source_sha256': digest, 'targets_sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
           'clavicle_root': depth(spec['clavicle_root_cursor_world_m']), 'sides': {},
           'mesh_digests': {o.name: _mesh_digest(o) for o in bpy.data.objects if o.type == 'MESH'}}
    for side, s in spec['sides'].items():
        shoulder = depth(s['shoulder_cursor_world_m'])
        region = {}
        for label, centre in [('shoulder', shoulder['centre_world_m']), ('elbow', s['elbow_world_m'])]:
            ids = np.linalg.norm(pts - centre, axis=1) < .075
            region[label] = {'vertices': int(ids.sum()), 'mean_weights': {
                n: float(weights[ids, i].mean()) for i, n in enumerate(names)
                if weights[ids, i].sum() > .01}}
        bones = {}
        for n in [side+k for k in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand', 'IndexProximal', 'MiddleProximal', 'LittleProximal')]:
            if n not in arm.data.bones:
                continue
            b = arm.data.bones[n]
            bones[n] = {'head': list(arm.matrix_world @ b.head_local), 'tail': list(arm.matrix_world @ b.tail_local),
                        'matrix_local': [list(r) for r in b.matrix_local], 'parent': b.parent.name if b.parent else None}
        rec['sides'][side] = {'shoulder': shoulder, 'regions': region, 'bones': bones}
    rec['garments'] = {}
    for o in bpy.data.objects:
        if o.type == 'MESH' and 'Cuff' in o.name:
            ns, ws = _weights(o)
            rec['garments'][o.name] = {n: [float(ws[:, i].min()), float(ws[:, i].max())]
                                       for i, n in enumerate(ns) if ws[:, i].max() > 0}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rec, indent=2)+'\n')
    print(json.dumps(rec, indent=2))


if __name__ == '__main__':
    main()
