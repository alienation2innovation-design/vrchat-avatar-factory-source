"""Development stage: explicit shoulder/elbow landmarks, fixed wrists and surface.

Run only through run_cli_stage with the capacity-one lease and open writer.
Also writes an isolated Blender hinge checkpoint; neither is Unity certified.
"""
from __future__ import annotations
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    from factory.supervisor.lease import assert_inherited_transaction
    assert_inherited_transaction('arm_chain_relocate')
    import bpy
    from mathutils import Vector, Quaternion, Matrix
    from factory.limbs.arm_chain import distribute_chain, flexion_hinge, rotation_to_flexion, unit
    from factory.limbs.jointmove import distal_fraction
    from blender_scripts.authoring.limb.elbow_relocate import (
        _weights, _world_points, _evaluated, _mesh_digest,
    )
    from blender_scripts.authoring.stage_report import write_stage_report

    argv = sys.argv[sys.argv.index('--')+1:]
    a = dict(zip(argv[::2], argv[1::2]))
    source, reference, targets, measurements, out = (
        Path(a[k]).resolve() for k in ('--source', '--reference', '--targets', '--measurements', '--out'))
    if out.exists():
        raise FileExistsError(out)
    spec = json.loads(targets.read_text())
    measured = json.loads(measurements.read_text())
    if sha(source) != spec['source_sha256'] or sha(reference) != spec['review_candidate_sha256']:
        raise ValueError('Source/reference hash mismatch')
    if measured['source_sha256'] != sha(source) or measured['targets_sha256'] != sha(targets):
        raise ValueError('Measurements belong to a different source/target set')
    # Live authority is checked by the host launcher: Blender's Python 3.11
    # cannot import the host mission dataclasses (mappingproxy defaults).
    writer = json.loads(Path(a['--authorization']).read_text())
    if writer['source_sha256'] != sha(source) or writer['targets_sha256'] != sha(targets):
        raise ValueError('Launch authorization is bound to different inputs')
    if writer['iteration_id'] != spec['writer_iteration']:
        raise ValueError('Wrong writer iteration')
    if set(spec['sides']) != {'Left', 'Right'}:
        raise ValueError('Independent left and right targets required')

    bpy.ops.wm.open_mainfile(filepath=str(reference), load_ui=False)
    approved_meshes = {o.name: _mesh_digest(o) for o in bpy.data.objects if o.type == 'MESH'}
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    before = {o.name: {'digest': _mesh_digest(o), 'evaluated': _evaluated(bpy, o), 'weights': _weights(o)} for o in meshes}
    if {n: v['digest'] for n, v in before.items()} != approved_meshes:
        raise ValueError('Landmarks were reviewed on a different neutral surface')
    if any(np.max(np.abs(np.array(p.matrix_basis)-np.eye(4))) > 1e-7 for p in arm.pose.bones):
        raise ValueError('Source is not neutral')
    if arm.animation_data and arm.animation_data.action:
        raise ValueError('Source carries an active action')
    M, Mi = arm.matrix_world.copy(), arm.matrix_world.inverted()
    bones_before = {b.name: np.array(b.matrix_local) for b in arm.data.bones}
    endpoints_before = {b.name: [list(b.head_local), list(b.tail_local)] for b in arm.data.bones}
    report = {'schema': 'af-explicit-arm-chain/1', 'status': 'DEVELOPMENT_NOT_UNITY_CERTIFIED',
              'source': {'path': str(source), 'sha256': sha(source)},
              'targets': {'path': str(targets), 'sha256': sha(targets)},
              'measurements': {'path': str(measurements), 'sha256': sha(measurements)},
              'writer_iteration': writer['iteration_id'], 'sides': {}, 'meshes': {}, 'refusals': []}
    plans = {}
    for side, sp in spec['sides'].items():
        names = [side+k for k in ('Shoulder', 'UpperArm', 'LowerArm', 'Hand')]
        c, u, f, h = (arm.data.bones[n] for n in names)
        S, E, W = np.array(M @ u.head_local), np.array(M @ f.head_local), np.array(M @ h.head_local)
        sn = np.array(measured['sides'][side]['shoulder']['centre_world_m'])
        en = np.array(sp['elbow_world_m'])
        # The old triangle is reported for comparison only; it cannot choose
        # the new anatomical direction. The target spec supplies that direction.
        reference_axis = unit(np.cross(unit(E-S), unit(W-E)))
        axis = flexion_hinge(en-sn, sp['flexion_direction_world'])
        bind = float(np.degrees(np.arccos(np.clip(unit(en-sn) @ unit(W-en), -1, 1))))
        plans[side] = {'names': names, 'shoulder': sn, 'elbow': en, 'wrist': W, 'hinge': axis, 'bind': bind}
        report['sides'][side] = {'old_shoulder_m': S.tolist(), 'shoulder_m': sn.tolist(),
            'old_elbow_m': E.tolist(), 'elbow_m': en.tolist(), 'wrist_m': W.tolist(),
            'elbow_shift_mm': float(np.linalg.norm(en-E)*1000), 'shoulder_shift_mm': float(np.linalg.norm(sn-S)*1000),
            'upper_length_mm': float(np.linalg.norm(en-sn)*1000), 'lower_length_mm': float(np.linalg.norm(W-en)*1000),
            'upper_fraction': float(np.linalg.norm(en-sn)/(np.linalg.norm(en-sn)+np.linalg.norm(W-en))),
            'hinge_world': axis.tolist(), 'absolute_bind_deg': bind,
            'hinge_reference_change_deg': float(np.degrees(np.arccos(np.clip(axis@reference_axis, -1, 1)))),
            'hinge_claim': 'Single mechanical hinge; plane needs visual and runtime verification'}

    bpy.context.view_layer.objects.active = arm
    for ob in bpy.context.selected_objects:
        ob.select_set(False)
    arm.select_set(True)
    bpy.ops.object.mode_set(mode='EDIT')
    for side, p in plans.items():
        c, u, f, h = (arm.data.edit_bones[n] for n in p['names'])
        cz = c.z_axis.copy()
        c.use_connect = False
        u.use_connect = False
        f.use_connect = False
        c.head = Mi @ Vector(measured['clavicle_root']['centre_world_m'])
        c.tail = u.head = Mi @ Vector(p['shoulder'])
        u.tail = f.head = Mi @ Vector(p['elbow'])
        f.tail = h.head.copy()
        c.align_roll(cz)
        local_hinge = Mi.to_3x3() @ Vector(p['hinge'])
        for b in (u, f):
            b.align_roll(local_hinge.cross((b.tail-b.head).normalized()))
        u['af_flexion_hinge_world'] = p['hinge'].tolist()
        f['af_flexion_hinge_world'] = p['hinge'].tolist()
    bpy.ops.object.mode_set(mode='OBJECT')
    allowed = {n for p in plans.values() for n in p['names'][:3]}
    changed_bones = []
    for b in arm.data.bones:
        changed = np.max(np.abs(np.array(b.matrix_local)-bones_before[b.name])) > 1e-6
        endpoint_changed = np.max(np.abs(np.array([b.head_local, b.tail_local])-endpoints_before[b.name])) > 1e-7
        if changed or endpoint_changed:
            changed_bones.append(b.name)
            if b.name not in allowed:
                raise ValueError('Unscoped bone changed: '+b.name)
    report['changed_bones'] = changed_bones

    body = bpy.data.objects['Beeruz_Body']
    for ob in meshes:
        names, old = before[ob.name]['weights']
        new = old.copy()
        pts = _world_points(ob)
        permitted = set()
        masks = {}
        for side, p in plans.items():
            triplet = p['names'][:3]
            if ob is body:
                columns = [names.index(n) for n in triplet]
                S, E, W = p['shoulder'], p['elbow'], p['wrist']
                upper, lower = unit(E-S), unit(W-E)
                sign = 1 if side == 'Left' else -1
                # Repartition the original arm-group support before the wrist,
                # including erroneous tails on the torso. A line projection
                # alone mistakes the vest hem for distal forearm surface.
                mask = ((pts-W)@lower < -.02)
                def segment_distance(start, end):
                    v = end-start
                    t = np.clip((pts-start)@v/(v@v), 0, 1)
                    return np.linalg.norm(pts-(start+t[:, None]*v), axis=1)
                radial = np.minimum(segment_distance(S, E), segment_distance(E, W))
                support = (1-distal_fraction(radial, .070, .110)) * distal_fraction(
                    pts[:, 0]*sign, abs(S[0])-.065, abs(S[0])+.015)
                new[:, columns] = distribute_chain(pts, old[:, columns], S, E, W,
                    shoulder_width=spec['shoulder_blend_width_m'], elbow_width=spec['elbow_blend_width_m'], only=mask,
                    arm_support=support)
                masks[side] = mask
                permitted.update(columns)
            elif ob.name == side+'ForearmCuff':
                columns = [names.index(n) for n in triplet if n in names]
                mass = old[:, columns].sum(axis=1)
                new[:, columns] = 0
                new[:, names.index(side+'LowerArm')] = mass
                permitted.update(columns)
        for j in permitted:
            changed = np.flatnonzero(np.abs(new[:, j]-old[:, j]) > 1e-9)
            vg = ob.vertex_groups[names[j]]
            for i in changed:
                vg.add([int(i)], float(new[i, j]), 'REPLACE')
        got_names, got = _weights(ob)
        others = [i for i in range(len(names)) if i not in permitted]
        if got_names != names or not np.array_equal(got[:, others], old[:, others]):
            raise ValueError('Unscoped weights changed: '+ob.name)
        err = float(np.abs(got.sum(axis=1)-old.sum(axis=1)).max())
        if err > 2e-7:
            raise ValueError('Per-vertex mass changed: '+ob.name)
        if masks:
            outside = ~np.logical_or.reduce(list(masks.values()))
            if not np.array_equal(got[outside], old[outside]):
                raise ValueError('Weights changed outside the arm regions')
        report['meshes'][ob.name] = {'vertices_reweighted': int(np.any(np.abs(got-old)>1e-7, axis=1).sum()),
                                     'max_weight_sum_delta': err}
    bpy.context.view_layer.update()
    for ob in meshes:
        same = _mesh_digest(ob) == before[ob.name]['digest']
        delta = float(np.max(np.abs(_evaluated(bpy, ob)-before[ob.name]['evaluated'])))
        report['meshes'][ob.name].update({'surface_data_unchanged': same, 'neutral_max_delta_m': delta})
        if not same or delta > 1e-6:
            raise ValueError('Neutral surface changed: '+ob.name)
    out.mkdir(parents=True, exist_ok=False)
    candidate = out/'rigged.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(candidate), compress=True)
    report['output'] = {'path': str(candidate), 'sha256': sha(candidate)}
    write_stage_report(candidate, 'arm_chain_relocate', extra={'development_only': True, 'source_sha256': sha(source)})
    (out/'arm_chain.json').write_text(json.dumps(report, indent=2)+'\n')

    # A separate, clearly labelled mechanical checkpoint. No runtime replay.
    arm.animation_data_clear()
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end = 1, 5
    proofs = []
    for frame, target in enumerate([None, 30, 60, 90, 120], 1):
        sc.frame_set(frame)
        for pb in arm.pose.bones:
            pb.matrix_basis = Matrix.Identity(4)
        for side, p in plans.items():
            pb = arm.pose.bones[side+'LowerArm']
            pb.rotation_mode = 'QUATERNION'
            local_axis = (M.to_3x3() @ pb.bone.matrix_local.to_3x3()).inverted() @ Vector(p['hinge'])
            delta = 0 if target is None else rotation_to_flexion(p['elbow']-p['shoulder'], p['wrist']-p['elbow'], p['hinge'], target)
            p['pose_delta_deg'] = delta
            pb.rotation_quaternion = Quaternion(local_axis, np.radians(delta))
            pb.keyframe_insert(data_path='rotation_quaternion', frame=frame)
        bpy.context.view_layer.update()
        item = {'frame': frame, 'target_deg': target, 'sides': {}}
        sc.timeline_markers.new('REST' if target is None else str(target)+' DEG', frame=frame)
        for side, p in plans.items():
            U, E, W = (np.array(M @ arm.pose.bones[side+n].head) for n in ('UpperArm', 'LowerArm', 'Hand'))
            actual = float(np.degrees(np.arccos(np.clip(unit(E-U)@unit(W-E), -1, 1))))
            R = np.array(Quaternion(Vector(p['hinge']), np.radians(p['pose_delta_deg'])).to_matrix())
            predicted_wrist = p['elbow']+R@(p['wrist']-p['elbow'])
            cuff = bpy.data.objects[side+'ForearmCuff']
            expected = p['elbow']+(before[cuff.name]['evaluated']-p['elbow'])@R.T
            cuff_error = float(np.linalg.norm(_evaluated(bpy, cuff)-expected, axis=1).max()*1000)
            elbow_error = float(np.linalg.norm(E-p['elbow'])*1000)
            wrist_error = float(np.linalg.norm(W-predicted_wrist)*1000)
            item['sides'][side] = {'absolute_flexion_deg': actual, 'elbow_drift_mm': elbow_error,
                                  'wrist_arc_residual_mm': wrist_error, 'cuff_rigid_residual_mm': cuff_error}
            if elbow_error > .01 or wrist_error > .01 or cuff_error > .01 or (target is not None and abs(actual-target)>.01):
                raise ValueError('Hinge proof failed: '+json.dumps(item))
        proofs.append(item)
    for fc in arm.animation_data.action.fcurves:
        for key in fc.keyframe_points:
            key.interpolation = 'LINEAR'
    arm.show_in_front = True
    arm.data.display_type = 'STICK'
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == 'VIEW_3D':
                area.spaces.active.shading.color_type = 'MATERIAL'
                area.spaces.active.shading.show_xray = False
    sc.frame_set(4)
    checkpoint = out/'checkpoint.blend'
    bpy.ops.wm.save_as_mainfile(filepath=str(checkpoint), compress=True)
    cp = {'schema': 'af-arm-chain-checkpoint/1', 'candidate': report['output'],
          'pose_evidence': 'BLENDER_MECHANICAL_HINGE_NOT_UNITY_VERIFIED', 'output_frames': 5,
          'frames': proofs, 'output': {'blend': str(checkpoint), 'sha256': sha(checkpoint)}, 'refusals': []}
    checkpoint.with_suffix('.checkpoint.json').write_text(json.dumps(cp, indent=2)+'\n')
    write_stage_report(checkpoint, 'arm_chain_checkpoint', extra={'development_only': True})
    print(json.dumps({'report': str(out/'arm_chain.json'), 'output': report['output'], 'checkpoint': cp}, indent=2))


if __name__ == '__main__':
    main()
