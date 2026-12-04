"""Memory-only normal serialization A/B. Never saves a candidate."""
import bpy,json,hashlib
import numpy as np
from pathlib import Path
out=Path(__file__).parent
objects=['Relay_Body','AF_COMPARE_v6_body','AF_SOURCE_Meshy_hand_Left','AF_SOURCE_Meshy_hand_Right']
def fingerprint(m):
    vals=[np.array([v.co[:] for v in m.vertices],np.float32),np.array([tuple(p.vertices) for p in m.polygons],np.int32),np.array([d.uv[:] for d in m.uv_layers.active.data],np.float32)]
    if m.shape_keys:vals += [np.array([v.co[:] for v in k.data],np.float32) for k in m.shape_keys.key_blocks]
    return [hashlib.sha256(v.tobytes()).hexdigest() for v in vals]
report={'diagnostic':True,'saved_candidate':False,'candidate_sha256':'2962a78b1928847492c61ab805dd45b8880460919fb17fd0efa7f566028c1037','objects':{}}
for name in objects:
    ob=bpy.data.objects[name];m=ob.data
    layer=m.attributes['custom_normal'];assert layer.domain=='POINT' and layer.data_type=='FLOAT_VECTOR'
    normals=np.array([v.vector[:] for v in layer.data],np.float32)
    before=fingerprint(m)
    m.attributes.remove(layer)
    m.normals_split_custom_set_from_vertices(normals.tolist())
    m.update();ob.update_tag(refresh={'DATA'});bpy.context.view_layer.update()
    idx=np.array([l.vertex_index for l in m.loops]);got=np.array([v.vector[:] for v in m.corner_normals])
    want=normals[idx].astype(float);want/=np.linalg.norm(want,axis=1)[:,None]
    angle=np.degrees(np.arccos(np.clip(np.sum(got*want,axis=1)/np.linalg.norm(got,axis=1),-1,1)))
    assert fingerprint(m)==before
    np.save(out/(name+'-source-normals.npy'),normals)
    report['objects'][name]={'before_storage':'FLOAT_VECTOR_POINT','after_storage':[(a.name,a.domain,a.data_type) for a in m.attributes if 'normal' in a.name],'max_angle_degrees':float(angle.max()),'p99_angle_degrees':float(np.quantile(angle,.99)),'geometry_uv_shape_arrays_unchanged':True,'corner_normal_max_component_error':float(np.abs(got-want).max())}
class AF_PT_normal_diagnostic(bpy.types.Panel):
    bl_label='UNSAVED normal-storage diagnostic';bl_idname='AF_PT_normal_diagnostic'
    bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='Relay Review'
    def draw(self,context):
        self.layout.label(text='NORMAL STORAGE DIAGNOSTIC ONLY')
        self.layout.label(text='Original directions through Blender codec')
        self.layout.label(text='All four meshes; geometry and UV unchanged')
        self.layout.label(text='No candidate saved or approved')
bpy.utils.register_class(AF_PT_normal_diagnostic)
(out/'normal-storage-diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
