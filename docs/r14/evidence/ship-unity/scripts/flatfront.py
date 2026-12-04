import bpy, sys, mathutils
a=sys.argv[sys.argv.index("--")+1:]
out=a[0]; sc=bpy.context.scene
sc.render.engine="BLENDER_WORKBENCH"; sc.render.resolution_x=2000; sc.render.resolution_y=2000
sc.display.shading.light="FLAT"; sc.display.shading.color_type="TEXTURE"; sc.display.shading.show_cavity=False
sc.view_settings.view_transform="Standard"
for o in bpy.data.objects: o.hide_render = o.name!="Lord_Z_Base_Body"
cam=bpy.data.cameras.new("c"); cam.type="ORTHO"; cam.ortho_scale=0.2; co=bpy.data.objects.new("c",cam); sc.collection.objects.link(co); sc.camera=co
co.location=(0,-1.0,1.60); co.rotation_euler=(1.5707963,0,0)
sc.render.filepath=out; bpy.ops.render.render(write_still=True)
