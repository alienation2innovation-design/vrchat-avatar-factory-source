"""Read-only source-relative surface diagnostics; never a visual certificate.

The caller binds files, registration and declared face scopes. These functions
measure those arrays. Finite rays do not prove absence of intersections, and
smooth normals do not repair geometry or establish tangent-map compatibility.
"""
from __future__ import annotations
import numpy as np


def _need(ok, message):
    if not ok:
        raise ValueError('source comparison: '+message)


def _mesh(positions, faces):
    p=np.asarray(positions,dtype=np.float64);f=np.asarray(faces)
    _need(p.ndim==2 and p.shape[1]==3 and len(p)>0 and np.isfinite(p).all(),'invalid positions')
    _need(f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.dtype.kind in 'iu'
          and f.min()>=0 and f.max()<len(p),'invalid faces')
    return p,f


def _unit(v):
    v=np.asarray(v,dtype=np.float64)
    length=np.sqrt((v[...,0]*v[...,0]+v[...,1]*v[...,1])+v[...,2]*v[...,2])
    _need(np.isfinite(v).all() and np.all(length>1e-20),'invalid normal/direction')
    return v/length[...,None]


def angles(a,b):
    a=_unit(a);b=_unit(b)
    dot=(a[...,0]*b[...,0]+a[...,1]*b[...,1])+a[...,2]*b[...,2]
    return np.degrees(np.arccos(np.clip(dot,-1,1)))


def normal_census(positions, faces, normals):
    """Exact-position groups; comparison reference is the lowest used row ID.

    This is a precisely defined reference-angle census, not the maximum angle
    over every pair in a group. Unused source rows cannot create a crack.
    """
    p,f=_mesh(positions,faces);n=np.asarray(normals,dtype=np.float64)
    _need(n.shape==p.shape,'normal count differs');used=np.unique(f)
    nn=_unit(n[used]);xyz,inverse=np.unique(p[used],axis=0,return_inverse=True)
    _,first=np.unique(inverse,return_index=True);a=angles(nn,nn[first[inverse]])
    return dict(used_render_vertices=len(used),unique_used_positions=len(xyz),
                split_used_rows=len(used)-len(xyz),
                reference_disagreement_rows_over_1_degree=int((a>1).sum()),
                reference_disagreement_rows_over_10_degrees=int((a>10).sum()),
                maximum_reference_angle_degrees=round(float(a.max()),6),
                angle_report_resolution_degrees=0.000001,
                acceptance_gate=False)


def _ids(values, upper, name):
    a=np.asarray(values)
    _need(a.ndim==1 and a.dtype.kind in 'iu' and len(a)>0
          and a.min()>=0 and a.max()<upper,name+' invalid')
    return a


def verify_preserved_faces(source,candidate,source_face_ids,candidate_face_ids,candidate_source_ids):
    """Require a bijection to declared complete source faces, same winding.

    Normals are deliberately a separate declared shading comparison. Every
    position, UV, material and shape delta in this held scope must be exact.
    The caller must include the ENTIRE held scope, not a selected good subset.
    """
    p,f=_mesh(source['positions'],source['faces']);q,g=_mesh(candidate['positions'],candidate['faces'])
    sids=_ids(source_face_ids,len(f),'source face IDs');cids=_ids(candidate_face_ids,len(g),'candidate face IDs')
    mapped=_ids(candidate_source_ids,len(f),'source correspondence')
    _need(len(sids)==len(cids)==len(mapped) and len(set(sids))==len(sids)
          and len(set(cids))==len(cids) and len(set(mapped))==len(mapped)
          and set(mapped)==set(sids),'preserved face correspondence is not bijective')
    _need(set(source.get('shapes',{}))==set(candidate.get('shapes',{})),'preserved shape inventory changed')
    for key in ('uv',):
        _need(np.asarray(source[key]).shape==(len(p),2) and np.asarray(candidate[key]).shape==(len(q),2),'invalid '+key)
    for name in source.get('shapes',{}):
        _need(np.shape(source['shapes'][name])==p.shape and np.shape(candidate['shapes'][name])==q.shape,'invalid shape '+name)
    for ci,si in zip(cids,mapped):
        a=f[si];b=g[ci]
        rotations=[np.roll(a,k) for k in range(3) if np.array_equal(p[np.roll(a,k)],q[b])]
        _need(len(rotations)==1,'preserved geometry/winding differs or degenerates')
        a=rotations[0]
        _need(np.array_equal(source['uv'][a],candidate['uv'][b]),'preserved UV differs')
        _need(source['materials'][si]==candidate['materials'][ci],'preserved material differs')
        for name in source.get('shapes',{}):
            _need(np.array_equal(source['shapes'][name][a],candidate['shapes'][name][b]),'preserved shape differs: '+name)
    return dict(faces=len(sids),positions_uv_shapes_materials_exact=True,normals_compared=False,
                correspondence='COMPLETE_FACES_CYCLIC_SAME_WINDING',acceptance_gate=False)


def verify_removed_source_faces(retained_source_ids,removed_source_ids):
    a=np.asarray(retained_source_ids);b=np.asarray(removed_source_ids)
    _need(a.ndim==b.ndim==1 and a.dtype.kind in 'iu' and b.dtype.kind in 'iu','invalid removal inventory')
    _need(not set(map(int,a)).intersection(map(int,b)),'removed source faces remain')
    return dict(removed_faces_absent=True,declared_removed_face_count=len(set(map(int,b))),acceptance_gate=False)


def _ray(positions,faces,origin,direction):
    tri=positions[faces];edge1=tri[:,1]-tri[:,0];edge2=tri[:,2]-tri[:,0]
    h=np.cross(direction,edge2);det=np.sum(edge1*h,axis=1);valid=np.abs(det)>1e-20
    s=origin-tri[:,0];u=np.zeros(len(faces));v=u.copy();t=u.copy()
    u[valid]=np.sum(s*h,axis=1)[valid]/det[valid];q=np.cross(s,edge1)
    v[valid]=np.sum(q*direction,axis=1)[valid]/det[valid]
    t[valid]=np.sum(q*edge2,axis=1)[valid]/det[valid]
    ids=np.flatnonzero(valid&(u>=-1e-10)&(v>=-1e-10)&(u+v<=1+1e-10)&(t>=0))
    ids=ids[np.argsort(t[ids])];groups=[]
    for i in ids:
        if not groups or abs(float(t[i])-groups[-1][0])>1e-8:groups.append([float(t[i]),[],set()])
        groups[-1][1].append(int(i));groups[-1][2].add(int(-np.sign(det[i])))
    return dict(intersections=len(groups),hits=[dict(distance=t,faces=ids,winding_signs=sorted(signs)) for t,ids,signs in groups])


def compare_ray_profiles(source_positions,source_faces,candidate_positions,candidate_faces,rays,*,max_distance):
    p,f=_mesh(source_positions,source_faces);q,g=_mesh(candidate_positions,candidate_faces)
    _need(isinstance(rays,list) and 0<len(rays)<=256,'bounded nonempty ray list required')
    _need(type(max_distance) in (int,float) and np.isfinite(max_distance) and max_distance>=0,'invalid distance bound')
    rows=[]
    for ray in rays:
        _need(isinstance(ray,dict) and set(ray)=={'origin','direction'},'explicit ray origin/direction required')
        o=np.asarray(ray['origin'],float);d=np.asarray(ray['direction'],float)
        _need(o.shape==d.shape==(3,) and np.isfinite(o).all(),'invalid ray');d=_unit(d)
        a=_ray(p,f,o,d);b=_ray(q,g,o,d)
        same=a['intersections']==b['intersections']
        if same:same=all(x['winding_signs']==y['winding_signs'] and abs(x['distance']-y['distance'])<=max_distance for x,y in zip(a['hits'],b['hits']))
        rows.append(dict(origin=o.tolist(),direction=d.tolist(),source=a,candidate=b,matches=bool(same)))
    return dict(status='SAMPLED_MATCH_ONLY' if all(x['matches'] for x in rows) else 'SAMPLED_DIFFERENCE',
                acceptance_gate=False,rows=rows,ray_merge_distance=1e-8,max_distance=max_distance,
                unverified=['unsampled surfaces','coplanar overlaps','visual quality','material/tangent appearance'])
