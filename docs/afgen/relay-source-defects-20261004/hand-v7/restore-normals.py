import bpy,json,numpy as np
from pathlib import Path
out=Path(__file__).parent
report={'diagnostic_only':True,'source':'normal-storage-diagnostic.json','meshes':{},'use_simplify':bpy.context.scene.render.use_simplify,'use_simplify_normals':bpy.context.scene.render.use_simplify_normals}
for name in ['Relay_Body','AF_COMPARE_v6_body','AF_SOURCE_Meshy_hand_Left','AF_SOURCE_Meshy_hand_Right']:
    ob=bpy.data.objects[name];m=ob.data
    saved=np.load(out/(name+'-source-normals.npy'));idx=np.array([l.vertex_index for l in m.loops])
    got=np.array([v.vector[:] for v in m.corner_normals]);want=saved[idx].astype(float);want/=np.linalg.norm(want,axis=1)[:,None]
    angle=np.degrees(np.arccos(np.clip(np.sum(got*want,axis=1)/np.linalg.norm(got,axis=1),-1,1)))
    worst=np.argsort(angle)[-16:][::-1]
    faces=np.empty(len(m.loops),int)
    for p in m.polygons:faces[list(p.loop_indices)]=p.index
    samples=[]
    for i in worst:
        poly=m.polygons[faces[i]]
        samples.append({'loop':int(i),'face':int(faces[i]),'vertex':int(idx[i]),'angle':float(angle[i]),'want':want[i].tolist(),'got':got[i].tolist(),'triangle':[m.vertices[v].co[:] for v in poly.vertices],'material':int(poly.material_index),'area':poly.area,'smooth':poly.use_smooth})
    report['meshes'][name]={'worst':samples,'counts':{str(t):int((angle>t).sum()) for t in [.1,1,10]},'shape_values':{k.name:k.value for k in m.shape_keys.key_blocks} if m.shape_keys else {},'sharp_edge_count':sum(e.use_edge_sharp for e in m.edges)}
    m.attributes.remove(m.attributes['custom_normal'])
    layer=m.attributes.new('custom_normal','FLOAT_VECTOR','POINT');layer.data.foreach_set('vector',saved.ravel())
    m.update();ob.update_tag(refresh={'DATA'});bpy.context.view_layer.update()
    report['meshes'][name]['source_values_restored_exact']=np.array_equal(np.array([v.vector[:] for v in layer.data],np.float32),saved)
for area in bpy.context.screen.areas:
    # Console retains its previous 3D space in spaces collection.
    for sp in area.spaces:
        if sp.type=='VIEW_3D':
            r=sp.region_3d;report['camera']={'rotation':list(r.view_rotation),'location':list(r.view_location),'distance':r.view_distance,'projection':r.view_perspective,'shading':sp.shading.type}
            break
bpy.utils.unregister_class(bpy.types.AF_PT_normal_diagnostic)
(out/'normal-outliers-and-restoration.json').write_text(json.dumps(report,indent=2)+'\n')
print('Original saved normals restored; no candidate saved',[(k,v['counts']) for k,v in report['meshes'].items()])
