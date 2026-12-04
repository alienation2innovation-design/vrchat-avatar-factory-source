"""Synthetic-only custom-normal Cycles compatibility check; no avatar loads."""
import argparse, json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))

def main():
    from factory.supervisor.lease import assert_inherited_transaction
    from factory.supervisor.attest import SOURCE_ENV
    assert_inherited_transaction('custom_normal_cycles_probe')
    if Path(os.environ.get(SOURCE_ENV,'')).resolve()!=Path(__file__).resolve():raise RuntimeError('attested probe source required')
    p=argparse.ArgumentParser();p.add_argument('--domain',choices=['CORNER','POINT','STANDARD'],required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(sys.argv[sys.argv.index('--')+1:]);a.out.mkdir(parents=True,exist_ok=False)
    import bpy,numpy as np
    from blender_scripts.qa.normal_transfer_probe import _image
    from blender_scripts.authoring.lb_retopo import s4_uvbake
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene=bpy.context.scene;scene.render.engine='CYCLES';scene.cycles.device='CPU'
    objs=[];nodes={}
    for name,z in (('source',.01),('target',0)):
        mesh=bpy.data.meshes.new(name);mesh.from_pydata([(-1,-1,z),(1,-1,z),(1,1,z),(-1,1,z)],[],[(0,1,2),(0,2,3)]);mesh.update()
        uv=mesh.uv_layers.new(name='UVMap');uv.data.foreach_set('uv',[0,0,1,0,1,1,0,0,1,1,0,1])
        for poly in mesh.polygons:poly.use_smooth=True
        expected=np.tile([.36,.48,.8] if name=='source' else [0,0,1],(len(mesh.loops),1)).astype(np.float32)
        if a.domain=='STANDARD':mesh.normals_split_custom_set(expected)
        else:
            layer=mesh.attributes.new(name='custom_normal',type='FLOAT_VECTOR',domain=a.domain)
            values=expected if a.domain=='CORNER' else expected[:len(mesh.vertices)]
            layer.data.foreach_set('vector',values.ravel());mesh.update()
        obj=bpy.data.objects.new(name,mesh);bpy.context.collection.objects.link(obj)
        mat=bpy.data.materials.new(name);mat.use_nodes=True;mesh.materials.append(mat)
        if name=='target':
            output=_image(bpy,'result',64,(0,0,0,1));node=mat.node_tree.nodes.new('ShaderNodeTexImage');node.image=output;nodes[name]=node
        objs.append(obj)
    bpy.context.view_layer.update()
    before={o.name:{'verts':len(o.data.vertices),'loops':len(o.data.loops),'vertex_normals':len(o.data.vertex_normals),'corner_normals':len(o.data.corner_normals),'storage':[(x.name,x.data_type,x.domain) for x in o.data.attributes if x.name=='custom_normal']} for o in objs}
    (a.out/'before.json').write_text(json.dumps(before,indent=2))
    s4_uvbake.bake_into(objs[0],[objs[1]],nodes,'NORMAL',extrusion=.05,ray=.10,margin=0)
    output.filepath_raw=str(a.out/'normal.png');output.file_format='PNG';output.save()
    (a.out/'report.json').write_text(json.dumps(dict(status='BAKE_COMPLETED',domain=a.domain,avatar_inputs=[],acceptance_gate=False)))
    print('BAKE_COMPLETED',a.domain)
if __name__=='__main__':main()
