import bpy, sys, json
from pathlib import Path
from mathutils import Quaternion, Vector
ROOT=Path(__file__).resolve().parents[2]
params=json.loads((ROOT/'.local/relay-hand-fit-20261004/hand-parameters-v1.json').read_text())
digest=sys.argv[sys.argv.index('--')+1]

def aim(area,target):
    where,distance=(0,0,.80),.65
    if target=='Whole avatar':where,distance=(0,0,0),3.2
    elif target in ('Left hand','Right hand'):
        s=params['sides'][target.split()[0]];p=[a+.055*b for a,b in zip(s['origin'],s['normal'])]
        where,distance=(p[0],-p[2],p[1]),.38
    sp=area.spaces.active;sp.region_3d.view_rotation=Quaternion((.7071068,.7071068,0,0))
    sp.region_3d.view_perspective='ORTHO';sp.region_3d.view_location=Vector(where);sp.region_3d.view_distance=distance

class RELAY_OT_view(bpy.types.Operator):
    bl_idname='relay.preview_view';bl_label='Relay inspection view'
    target:bpy.props.StringProperty(default='Face')
    def execute(self,context):aim(context.area,self.target);return {'FINISHED'}

class RELAY_OT_face(bpy.types.Operator):
    bl_idname='relay.preview_face';bl_label='Relay face preview'
    state:bpy.props.StringProperty(default='Neutral')
    weight:bpy.props.FloatProperty(default=1)
    def execute(self,context):
        obj=bpy.data.objects['Relay_Body'];obj.show_only_shape_key=False;obj.active_shape_key_index=0
        keys=obj.data.shape_keys.key_blocks
        for key in keys:key.value=0
        if self.state=='Blink':
            frames=[(0,None),(.25,'AF_Blink_025'),(.5,'AF_Blink_050'),(.75,'AF_Blink_075'),(1,'Blink')]
            value=max(0,min(1,self.weight))
            for (low,a),(high,b) in zip(frames,frames[1:]):
                if low<=value<=high:
                    t=(value-low)/(high-low)
                    if a:keys[a].value=1-t
                    keys[b].value=t
                    break
        elif self.state!='Neutral':keys[self.state].value=self.weight
        context.scene['relay_review_state']=self.state+' '+str(self.weight);context.view_layer.update()
        return {'FINISHED'}

class RELAY_PT_review(bpy.types.Panel):
    bl_label='Relay - source comparison';bl_idname='RELAY_PT_live_face_review'
    bl_space_type='VIEW_3D';bl_region_type='UI';bl_category='Relay Review'
    def draw(self,context):
        layout=self.layout;layout.label(text='Candidate: '+digest[:12]);layout.label(text='Hand normals v7; wrist and blink OPEN')
        for label in ('Whole avatar','Face','Left hand','Right hand'):
            op=layout.operator('relay.preview_view',text=label);op.target=label
        layout.separator()
        poses=[('Neutral','Neutral',0),('Mouth AA','vrc.v_aa',1),('Blink 25%','Blink',.25),('Blink 50%','Blink',.5),('Blink 75%','Blink',.75),('Blink 100%','Blink',1),('Happy','exp_happy',1),('Sad','exp_sad',1)]
        for label,key,weight in poses:
            op=layout.operator('relay.preview_face',text=label);op.state=key;op.weight=weight
        layout.label(text='State: '+str(context.scene.get('relay_review_state','Neutral')))
        layout.label(text='Memory-only controls; do not save')

for cls in (RELAY_OT_view,RELAY_OT_face,RELAY_PT_review):bpy.utils.register_class(cls)
def setup():
    obj=bpy.data.objects['Relay_Body'];bpy.ops.object.select_all(action='DESELECT');obj.select_set(True);bpy.context.view_layer.objects.active=obj
    obj.show_only_shape_key=False;obj.active_shape_key_index=0
    for key in obj.data.shape_keys.key_blocks:key.value=0
    for win in bpy.context.window_manager.windows:
        for area in win.screen.areas:
            if area.type=='VIEW_3D':
                sp=area.spaces.active;sp.shading.type='MATERIAL';sp.shading.use_scene_world=False;sp.shading.use_scene_lights=False
                sp.show_region_ui=True;sp.overlay.show_overlays=False;aim(area,'Right hand')
    return None
bpy.app.timers.register(setup,first_interval=1)

def load_comparison():
    path=Path(__file__).with_name('compare.py')
    exec(compile(path.read_text(),str(path),'exec'),{'__file__':str(path),'__name__':'relay_live_compare'})
    return None
bpy.app.timers.register(load_comparison,first_interval=3)
