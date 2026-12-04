"""Unsaved live comparison of original Meshy, v6 and v7. No authoring."""
import bpy, sys, json, hashlib
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(R))
from blender_scripts.authoring import relay_source_import as I
from factory.dcc import relay_hand_fit as F
job=json.loads((R/'.local/relay-source-comparison-hand-v7-20261004/job-hand-v7.json').read_text())
cs=job['construction_source']; p=json.loads((R/cs['hand_parameters']['path']).read_text())
raw=cs['source_hand']; src=I.load_source(R/raw['path'],raw['sha256'])
oldpath=R/'builds/_work/relay-v1/functional-hand-v6-20261004T062811Z/hand.blend'
assert I.sha(oldpath)=='0bd0325210e7570260f6118a3a1f6f04344b01e96655f39369e8ddb43cc33010'
body=bpy.data.objects['Relay_Body']
with bpy.data.libraries.load(str(oldpath),link=False) as (available,requested):
    requested.objects=['Relay_Body']
old=requested.objects[0];old.name='AF_COMPARE_v6_body';bpy.context.collection.objects.link(old);old.hide_set(True)
before=set(bpy.data.objects)
bpy.ops.import_scene.gltf(filepath=str(R/raw['path']),merge_vertices=False)
imported=[o for o in bpy.data.objects if o not in before]
assert len(imported)==1 and imported[0].type=='MESH'
raw_mat=imported[0].data.materials[0]
imported[0].name='AF_SOURCE_raw_unregistered';imported[0].hide_set(True)
sources={}
for side in ('Left','Right'):
    attrs,faces=F.transform_attributes({'POSITION':src['positions'].astype(float),'NORMAL':src['normals'].astype(float),'TEXCOORD_0':src['uv'].astype(float)},src['indices'],p['sides'][side]['matrix'],declared_reflection=side=='Right')
    mesh=bpy.data.meshes.new('AF_SOURCE_Meshy_hand_'+side)
    mesh.from_pydata(I.convert_positions(attrs['POSITION']).tolist(),[],faces.tolist());mesh.update()
    for poly in mesh.polygons:poly.use_smooth=True
    norm=I.convert_positions(attrs['NORMAL']);norm/=np.linalg.norm(norm,axis=1)[:,None]
    mesh.attributes.new('custom_normal','FLOAT_VECTOR','POINT').data.foreach_set('vector',norm.ravel())
    mesh.uv_layers.new(name='UVMap').data.foreach_set('uv',I.convert_uv(attrs['TEXCOORD_0'])[faces.ravel()].ravel())
    mesh.materials.append(raw_mat)
    obj=bpy.data.objects.new('AF_SOURCE_Meshy_hand_'+side,mesh);bpy.context.collection.objects.link(obj)
    obj['source_sha256']=raw['sha256'];obj['diagnostic']='Exact uncut original under measured fit; not assembled'
    obj.hide_set(True);sources[side]=obj

def show(mode):
    body.hide_set(mode!='v7');old.hide_set(mode!='v6')
    for side,obj in sources.items():obj.hide_set(mode!='raw'+side)
    for name in ('Relay_LeftEye','Relay_RightEye'):bpy.data.objects[name].hide_set(mode.startswith('raw'))
    bpy.context.scene['af_comparison']=mode
    bpy.context.view_layer.update()

class AF_OT_meshy_compare(bpy.types.Operator):
    bl_idname='relay.meshy_compare';bl_label='Meshy comparison'
    mode:bpy.props.StringProperty(default='v7')
    def execute(self,context):show(self.mode);return {'FINISHED'}
class AF_PT_meshy_compare(bpy.types.Panel):
    bl_label='Original Meshy / previous / repair';bl_idname='AF_PT_meshy_compare'
    bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='Relay Review'
    def draw(self,context):
        self.layout.label(text='Showing: '+context.scene.get('af_comparison','v7'))
        for label,mode in [('Repair v7 - 2962a78b','v7'),('Previous v6 - 0bd03252','v6'),('Original Meshy - Left','rawLeft'),('Original Meshy - Right','rawRight')]:
            self.layout.operator('relay.meshy_compare',text=label).mode=mode
        self.layout.label(text='Same camera; originals use measured fit')
        self.layout.label(text='Raw is uncut; no motion/approval claim')
for cls in (AF_OT_meshy_compare,AF_PT_meshy_compare):bpy.utils.register_class(cls)
show('v7')
body.select_set(True);bpy.context.view_layer.objects.active=body
print('MESHY COMPARISON READY',raw['sha256'])
