import bpy, sys, json, mathutils
spec=json.load(open(sys.argv[sys.argv.index("--")+1]))
sc=bpy.context.scene; sc.render.engine="BLENDER_WORKBENCH"; sc.render.resolution_x=spec.get("res",800); sc.render.resolution_y=spec.get("res",800)
sc.display.shading.light="STUDIO"; sc.display.shading.color_type="TEXTURE"
for o in bpy.data.objects: o.hide_render = o.name!="Lord_Z_Base_Body"
body=bpy.data.objects["Lord_Z_Base_Body"]; keys=body.data.shape_keys.key_blocks
cam=bpy.data.cameras.new("c"); cam.type="ORTHO"; co=bpy.data.objects.new("c",cam); sc.collection.objects.link(co); sc.camera=co
for state,vals in spec["states"].items():
    for k in keys: k.value=0
    for k,v in vals.items(): keys[k].value=v
    for vn,(tgt,dirv,scale) in spec["views"].items():
        cam.ortho_scale=scale; d=mathutils.Vector(dirv).normalized(); t=mathutils.Vector(tgt); co.location=t+d*3; co.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler()
        sc.render.filepath=spec["out"]+"\\"+state+"_"+vn+".png"; bpy.ops.render.render(write_still=True)
