"""Append shoulder elevation checks to an exact, preserved elbow checkpoint."""
import sys
import json
import hashlib
from pathlib import Path
REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))


def main():
    from factory.supervisor.lease import assert_inherited_transaction
    assert_inherited_transaction('arm_chain_shoulder_checkpoint')
    import bpy
    import numpy as np
    from mathutils import Vector, Quaternion
    from factory.limbs.arm_chain import rotation_to_flexion
    from blender_scripts.authoring.limb.elbow_relocate import _evaluated, _mesh_digest
    from blender_scripts.authoring.stage_report import write_stage_report
    args = sys.argv[sys.argv.index('--')+1:]
    a = dict(zip(args[::2], args[1::2]))
    source, report_path, out = (Path(a[k]).resolve() for k in ('--source', '--report', '--out'))
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    if out.exists():
        raise FileExistsError(out)
    cp = json.loads(source.with_suffix('.checkpoint.json').read_text())
    report = json.loads(report_path.read_text())
    if sha(source) != cp['output']['sha256'] or cp['candidate']['sha256'] != report['output']['sha256']:
        raise ValueError('Candidate/checkpoint lineage mismatch')
    bpy.ops.wm.open_mainfile(filepath=str(source), load_ui=False)
    sc = bpy.context.scene
    arm = next(o for o in bpy.data.objects if o.type == 'ARMATURE')
    body = bpy.data.objects['Beeruz_Body']
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    digests = {o.name: _mesh_digest(o) for o in meshes}
    sc.frame_set(1)
    rest = _evaluated(bpy, body)
    edges = np.array([list(e.vertices) for e in body.data.edges])
    lengths = np.linalg.norm(rest[edges[:, 0]]-rest[edges[:, 1]], axis=1)
    central = (abs(rest[:, 0])<.13) & (rest[:, 2]>1.1) & (rest[:, 2]<1.44)
    for side in report['sides']:
        pb = arm.pose.bones[side+'UpperArm']
        pb.rotation_mode = 'QUATERNION'
        for frame in range(1, 6):
            pb.rotation_quaternion = (1, 0, 0, 0)
            pb.keyframe_insert(data_path='rotation_quaternion', frame=frame)
    extra = []
    for frame, label in [(6, 'SHOULDER ABDUCT 45'), (7, 'SHOULDER FORWARD 45 ELBOW 90')]:
        sc.frame_set(frame)
        rotations = {}
        for side, s in report['sides'].items():
            S, E, W = (np.array(s[k]) for k in ('shoulder_m', 'elbow_m', 'wrist_m'))
            hu = Vector((0, -1 if side == 'Left' else 1, 0)) if frame == 6 else Vector(s['hinge_world'])
            hf = Vector(s['hinge_world'])
            delta = 0 if frame == 6 else rotation_to_flexion(E-S, W-E, hf, 90)
            rotations[side] = (np.array(Quaternion(hu, np.radians(45)).to_matrix()),
                               np.array(Quaternion(hf, np.radians(delta)).to_matrix()))
            for segment, axis, angle in [('UpperArm', hu, 45), ('LowerArm', hf, delta)]:
                pb = arm.pose.bones[side+segment]
                pb.rotation_mode = 'QUATERNION'
                rw = arm.matrix_world.to_3x3() @ pb.bone.matrix_local.to_3x3()
                pb.rotation_quaternion = Quaternion(rw.inverted() @ axis, np.radians(angle))
                pb.keyframe_insert(data_path='rotation_quaternion', frame=frame)
        bpy.context.view_layer.update()
        posed = _evaluated(bpy, body)
        item = {'frame': frame, 'label': label, 'sides': {},
                'central_chest_max_displacement_mm': float(np.linalg.norm(posed[central]-rest[central], axis=1).max()*1000)}
        for side, s in report['sides'].items():
            S, E, W = (np.array(s[k]) for k in ('shoulder_m', 'elbow_m', 'wrist_m'))
            Ru, Rf = rotations[side]
            elbow = np.array(arm.matrix_world @ arm.pose.bones[side+'LowerArm'].head)
            wrist = np.array(arm.matrix_world @ arm.pose.bones[side+'Hand'].head)
            er = float(np.linalg.norm(elbow-(S+Ru@(E-S)))*1000)
            wr = float(np.linalg.norm(wrist-(S+Ru@((E-S)+Rf@(W-E))))*1000)
            near = np.linalg.norm(rest-S, axis=1)<.15
            em = near[edges[:, 0]] & near[edges[:, 1]] & (lengths>1e-7)
            ratio = np.linalg.norm(posed[edges[em, 0]]-posed[edges[em, 1]], axis=1)/lengths[em]
            item['sides'][side] = {'elbow_arc_residual_mm': er, 'wrist_arc_residual_mm': wr,
                                  'shoulder_region_edge_ratio_p01_p99': np.percentile(ratio, [1,99]).tolist(),
                                  'shoulder_region_edges_over_3x': int((ratio>3).sum())}
            if max(er, wr)>.01:
                raise ValueError('Hierarchy motion mismatch')
        sc.timeline_markers.new(label, frame=frame)
        extra.append(item)
    sc.frame_end = 7
    for fc in arm.animation_data.action.fcurves:
        for key in fc.keyframe_points:
            key.interpolation = 'LINEAR'
    if any(_mesh_digest(o) != digests[o.name] for o in meshes):
        raise ValueError('Motion check changed mesh data')
    sc.frame_set(4)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
    cp['output_frames'] = 7
    cp['shoulder_frames'] = extra
    cp['source_checkpoint'] = {'path': str(source), 'sha256': sha(source)}
    cp['output'] = {'blend': str(out), 'sha256': sha(out)}
    out.with_suffix('.checkpoint.json').write_text(json.dumps(cp, indent=2)+'\n')
    write_stage_report(out, 'arm_chain_shoulder_checkpoint', extra={'review_only': True})
    print(json.dumps(extra, indent=2))


if __name__ == '__main__':
    main()
