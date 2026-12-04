import bpy, sys, json, math, mathutils
a=sys.argv[sys.argv.index("--")+1:]
out=a[0]; names=a[1].split(","); tgt=[float(x) for x in a[2].split(",")]; scale=float(a[3]); dirv=[float(x) for x in a[4].split(",")]; wire=a[5]=="wire"
sc=bpy.context.scene
sc.render.engine="BLENDER_WORKBENCH"; sc.render.resolution_x=1000; sc.render.resolution_y=1000
sc.display.shading.light="STUDIO"; sc.display.shading.color_type=("TEXTURE" if (len(a)>6 and a[6]=="tex") else "MATERIAL")
sc.display.shading.show_cavity=False
for o in bpy.data.objects:
    o.hide_render = o.name not in names
for n in names:
    o=bpy.data.objects[n]
    if o.type=="MESH":
        for m in o.modifiers:
            if m.type=="ARMATURE": m.show_render=True
if wire:
    for n in names:
        o=bpy.data.objects[n]
        if o.type=="MESH":
            w=o.modifiers.new("w","WIREFRAME"); w.thickness=0.0004; w.use_replace=False
cam=bpy.data.cameras.new("c"); cam.type="ORTHO"; cam.ortho_scale=scale
co=bpy.data.objects.new("c",cam); sc.collection.objects.link(co); sc.camera=co
d=mathutils.Vector(dirv).normalized(); t=mathutils.Vector(tgt)
co.location=t+d*3; co.rotation_euler=(-d).to_track_quat('-Z','Y').to_euler()
sc.render.filepath=out; bpy.ops.render.render(write_still=True)
