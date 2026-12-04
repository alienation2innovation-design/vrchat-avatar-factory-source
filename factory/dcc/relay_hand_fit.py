"""Finite in-memory Relay hand fitting/cuts; no file writer or acceptance gate.

Callers must bind sources, measured landmarks, explicit cut planes and scopes.
This module never chooses anatomy from a name, reflects a missing measurement,
or connects independently cut rings by pretending they already correspond.
"""
from __future__ import annotations

from collections import defaultdict, deque
import numpy as np


class FitError(ValueError): pass


def need(ok, message):
    if not ok: raise FitError(message)


def unit(v):
    v=np.asarray(v,dtype=float);n=float(np.linalg.norm(v))
    need(v.shape==(3,) and np.isfinite(v).all() and n>1e-12,'finite nonzero direction required')
    return v/n


def similarity(source, target, *, reflect_x=False):
    """Positive uniform scale and proper rotation after an explicit X reflection."""
    a=np.asarray(source,float);b=np.asarray(target,float)
    need(type(reflect_x) is bool,'reflection must be explicit boolean')
    need(a.ndim==2 and a.shape==b.shape and a.shape[1]==3 and len(a)>=3
         and np.isfinite(a).all() and np.isfinite(b).all(),'finite paired landmarks required')
    reflection=np.diag([-1. if reflect_x else 1.,1.,1.]);ar=a@reflection.T
    x=ar-ar.mean(0);y=b-b.mean(0)
    for cloud in (x,y):
        s=np.linalg.svd(cloud,compute_uv=False)
        need(s[0]>1e-12 and s[1]>s[0]*1e-10,'coincident/collinear landmarks cannot determine a hand frame')
    u,_,vt=np.linalg.svd(y.T@x);d=np.eye(3);d[2,2]=np.linalg.det(u@vt)
    rotation=u@d@vt;scale=float(np.sum((x@rotation.T)*y)/np.sum(x*x))
    need(np.isfinite(scale) and scale>0,'positive measured scale required')
    t=b.mean(0)-scale*rotation@ar.mean(0);matrix=np.eye(4)
    matrix[:3,:3]=scale*rotation@reflection;matrix[:3,3]=t
    residual=np.linalg.norm(transform_points(a,matrix)-b,axis=1)
    return {'matrix':matrix.tolist(),'scale':scale,'determinant_sign':-1 if reflect_x else 1,
            'reflection':'EXPLICIT_X' if reflect_x else 'NONE','residuals':residual.tolist(),
            'rms_residual':float(np.sqrt(np.mean(residual**2))),'max_residual':float(residual.max())}


def _matrix(matrix):
    t=np.asarray(matrix,float)
    need(t.shape==(4,4) and np.isfinite(t).all() and np.array_equal(t[3],[0,0,0,1]),'finite affine matrix required')
    a=t[:3,:3];gram=a.T@a;s=float(np.trace(gram)/3)
    need(s>1e-20 and np.allclose(gram,np.eye(3)*s,rtol=1e-9,atol=1e-12*s),'uniform nonsingular similarity required')
    return t


def transform_points(points,matrix):
    t=_matrix(matrix);p=np.asarray(points,float)
    need(p.ndim==2 and p.shape[1]==3 and np.isfinite(p).all(),'finite positions required')
    return p@t[:3,:3].T+t[:3,3]


def _mesh(attributes,faces):
    need(isinstance(attributes,dict) and set(attributes) in ({'POSITION','NORMAL','TEXCOORD_0'},
         {'POSITION','NORMAL','TEXCOORD_0','TANGENT'}),'only bound glTF surface attributes supported')
    arrays={k:np.asarray(v) for k,v in attributes.items()};n=len(arrays['POSITION'])
    need(n>0,'empty surface')
    for k,a in arrays.items():
        width={'POSITION':3,'NORMAL':3,'TEXCOORD_0':2,'TANGENT':4}[k]
        need(a.shape==(n,width) and a.dtype.kind=='f' and np.isfinite(a).all(),'finite matching float attributes required')
    need(np.all(np.linalg.norm(arrays['NORMAL'],axis=1)>0),'zero source normal')
    f=np.asarray(faces)
    need(f.ndim==2 and f.shape[1]==3 and len(f)>0 and f.dtype.kind in 'iu'
         and f.min()>=0 and f.max()<n,'valid triangle indices required')
    return arrays,f.astype(np.int64,copy=False)


def transform_attributes(attributes,faces,matrix,*,declared_reflection):
    arrays,f=_mesh(attributes,faces);t=_matrix(matrix);a=t[:3,:3]
    sign=-1 if np.linalg.det(a)<0 else 1
    need(type(declared_reflection) is bool and declared_reflection==(sign<0),'undeclared/wrong reflection')
    out={k:v.copy() for k,v in arrays.items()}
    out['POSITION']=transform_points(arrays['POSITION'],t).astype(arrays['POSITION'].dtype)
    normals=arrays['NORMAL'].astype(float)@np.linalg.inv(a)
    out['NORMAL']=(normals/np.linalg.norm(normals,axis=1)[:,None]).astype(arrays['NORMAL'].dtype)
    if 'TANGENT' in out:
        tangent=arrays['TANGENT'][:,:3].astype(float)@a.T
        length=np.linalg.norm(tangent,axis=1);need(np.all(length>0),'zero tangent')
        out['TANGENT'][:,:3]=tangent/length[:,None]
        need(np.all(np.isin(arrays['TANGENT'][:,3],[-1,1])),'invalid tangent handedness')
        out['TANGENT'][:,3]*=sign
    return out,f[:,[0,2,1]].copy() if sign<0 else f.copy()


def _plane(vertices,origin,normal):
    o=np.asarray(origin,float);n=unit(normal)
    need(o.shape==(3,) and np.isfinite(o).all(),'finite plane origin required')
    return (np.asarray(vertices,float)-o)@n


def distal_component(vertices,faces,origin,normal,seed_face):
    """Face component in positive half-space, joined across exact-position edges.

    A shared edge entirely behind the plane cannot connect two distal patches.
    UV duplicate rows share connectivity labels only; no attributes are welded.
    """
    v=np.asarray(vertices,float);f=np.asarray(faces)
    need(v.ndim==2 and v.shape[1]==3 and np.isfinite(v).all(),'finite positions required')
    need(f.ndim==2 and f.shape[1]==3 and f.dtype.kind in 'iu' and len(f)>0
         and f.min()>=0 and f.max()<len(v),'valid triangles required')
    need(type(seed_face) in (int,np.int64,np.int32) and 0<=seed_face<len(f),'seed triangle required')
    d=_plane(v,origin,normal);eligible=np.max(d[f],axis=1)>0
    need(eligible[seed_face],'seed is not distal to cut')
    _,labels=np.unique(v,axis=0,return_inverse=True);edge_faces=defaultdict(list);face_edges={}
    for fi in np.flatnonzero(eligible):
        tri=f[fi];keys=[]
        for i in range(3):
            a,b=tri[i],tri[(i+1)%3]
            if max(d[a],d[b])>0:
                key=tuple(sorted((int(labels[a]),int(labels[b]))));edge_faces[key].append(int(fi));keys.append(key)
        face_edges[int(fi)]=keys
    seen={int(seed_face)};queue=deque(seen)
    while queue:
        fi=queue.popleft()
        for key in face_edges[fi]:
            adjacent=edge_faces[key];need(len(adjacent)<=2,'selected distal component has nonmanifold edge')
            for other in adjacent:
                if other not in seen:seen.add(other);queue.append(other)
    return np.asarray(sorted(seen),np.int64)


def clip_patch(attributes,faces,patch_ids,origin,normal,*,keep_positive):
    """Clip only explicit faces; retain original attribute prefix and source map.

    Generated vertices use linear source edge interpolation (normalized vector
    attributes). Original normal/UV rows are untouched. Geometry-equivalent seam
    edges share bit-identical cut XYZ but keep their independent UV/normal rows.
    No caps/bridges or inferred attachment verdict are produced.
    """
    arrays,f=_mesh(attributes,faces);v=arrays['POSITION'];ids=np.asarray(patch_ids)
    need(type(keep_positive) is bool and ids.ndim==1 and len(ids)>0 and ids.dtype.kind in 'iu'
         and ids.min()>=0 and ids.max()<len(f) and len(np.unique(ids))==len(ids),'unique valid patch IDs required')
    d=_plane(v,origin,normal);selected=np.unique(f[ids])
    need(np.all(np.abs(d[selected])>1e-10),'cut passes through a source vertex; choose an explicitly bounded nearby plane')
    signed=d if keep_positive else -d
    retained=set(range(len(f)))-set(ids.tolist());replaced=[];new_faces=[];origins=[];edge_cache={};geo_cache={};sources=[]
    added={k:[] for k in arrays};_,labels=np.unique(v,axis=0,return_inverse=True)

    def intersection(a,b):
        key=tuple(sorted((int(a),int(b))))
        if key in edge_cache:return edge_cache[key]
        a,b=key;t=float(d[a]/(d[a]-d[b]));index=len(v)+len(sources)
        need(0<t<1,'invalid edge crossing')
        gkey=tuple(sorted((int(labels[a]),int(labels[b]))))
        if gkey not in geo_cache:
            ga,gb=(a,b) if labels[a]<labels[b] else (b,a)
            gt=float(d[ga]/(d[ga]-d[gb]));geo_cache[gkey]=((1-gt)*v[ga].astype(float)+gt*v[gb]).astype(v.dtype)
        for name,values in arrays.items():
            value=(1-t)*values[a].astype(float)+t*values[b]
            if name=='POSITION':value=geo_cache[gkey]
            if name=='NORMAL':value=unit(value)
            if name=='TANGENT':
                need(values[a,3]==values[b,3],'cut crosses opposite tangent signs')
                value[:3]=unit(value[:3]);value[3]=values[a,3]
            added[name].append(np.asarray(value,dtype=values.dtype))
        edge_cache[key]=index;sources.append({'vertex':index,'edge':[a,b],'t':t})
        return index

    for fi in ids:
        tri=f[fi];inside=signed[tri]>0
        if inside.all():retained.add(int(fi));continue
        replaced.append(int(fi))
        if not inside.any():continue
        poly=[]
        for i in range(3):
            a,b=int(tri[i]),int(tri[(i+1)%3])
            if signed[a]>0:poly.append(a)
            if (signed[a]>0)!=(signed[b]>0):poly.append(intersection(a,b))
        for j in range(1,len(poly)-1):new_faces.append([poly[0],poly[j],poly[j+1]]);origins.append(int(fi))
    kept=sorted(retained);out={k:np.concatenate([a,np.asarray(added[k],dtype=a.dtype).reshape(-1,a.shape[1])]) for k,a in arrays.items()}
    new=np.asarray(new_faces,np.int64).reshape(-1,3)
    if len(new):
        xyz=out['POSITION'][new].astype(float)
        need(np.all(np.linalg.norm(np.cross(xyz[:,1]-xyz[:,0],xyz[:,2]-xyz[:,0]),axis=1)>0),'degenerate cut triangle')
    return {'attributes':out,'faces':np.concatenate([f[kept],new]),'retained_original_face_ids':kept,
            'replaced_original_face_ids':sorted(replaced),'new_face_source_ids':origins,'new_vertex_sources':sources,
            'acceptance_gate':False,'status':'PROVISIONAL_UNJOINED_CUT'}
