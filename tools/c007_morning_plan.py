"""Morning M1-M3: smooth raw cloth, inset by its envelope, prove to first red."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from factory.avatar import c007_seamless as C
from factory.avatar import c5_compat, c5_derive as D, c5_torso
from tools import c007_rev4c_plan as R
from tools import c007_rev4f_plan as E

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'docs/r14/evidence/base-v1/candidate5/torso/c007-morning'
LEDGER=OUT/'EXPERIMENT-LEDGER.json'

def write(doc):
    OUT.mkdir(parents=True,exist_ok=True); LEDGER.write_text(json.dumps(doc,indent=2)+'\n','utf-8',newline='\n')

def vertex_partition(faces, face_zones, count):
    incident=[set() for _ in range(count)]
    graph=[set() for _ in range(count)]
    for fi,face in enumerate(np.asarray(faces,np.int64)):
        for v in face: incident[int(v)].add(str(face_zones[fi]))
        for a,b in zip(face,np.roll(face,-1)): graph[int(a)].add(int(b)); graph[int(b)].add(int(a))
    zone=np.asarray([rows == {C.UNDER_GARMENT_ZONE} for rows in incident],bool)
    boundary=np.asarray([zone[i] and any(not zone[j] for j in graph[i]) for i in range(count)],bool)
    return zone,boundary

def majority_face_zones(faces,vertex_zones):
    out=[]
    for face in np.asarray(faces,np.int64):
        values,counts=np.unique(vertex_zones[face],return_counts=True); out.append(values[int(np.argmax(counts))])
    return np.asarray(out,object)

def highpass_max(points,faces,mask):
    points=np.asarray(points,float); faces=np.asarray(faces,np.int64); mask=np.asarray(mask,bool)
    normals=D.tri_vertex_normals(points,faces); graph=[set() for _ in points]
    for face in faces:
        for a,b in zip(face,np.roll(face,-1)): graph[int(a)].add(int(b)); graph[int(b)].add(int(a))
    values=[]
    for i in np.flatnonzero(mask):
        if graph[i]:
            mean=points[np.asarray(sorted(graph[i]),np.int64)].mean(0)
            values.append(abs(float(np.dot(points[i]-mean,normals[i])))*1000.0)
    return float(max(values,default=0.0))

def main():
    ledger={'schema':'af-c007-morning-ledger/1','directive':'docs/handoffs/2026-10-17-morning-order.md','experiment_limit':1,'experiments':[{'id':'M8_SMOOTH_THEN_OFFSET','status':'RUNNING'}],'blender_started':False,'c007':'NOT_STARTED'}; write(ledger)
    prepared=R._prepare_loops()
    cloth_v=np.asarray(prepared['cut']['cloth']['vertices'],float); cloth_f=np.asarray(prepared['cut']['cloth']['faces'],np.int64); cloth_loop=prepared['cut']['cloth']['hem_loop']
    remaining=[loop for loop in D.boundary_loops_tri(cloth_f) if set(loop)!=set(cloth_loop)]
    hip_loops=sorted(remaining,key=lambda loop:float(cloth_v[np.asarray(loop),2].mean()))[:2]
    m8=C.smooth_then_offset_cloth_sheet(cloth_v,cloth_f,hem_loop=cloth_loop,hip_loops=hip_loops,t_mean_mm=float(prepared['gap']['signed_mean_mm']),iterations=200, allow_irregular_taubin=True,feather_rings=3,radial_only=True)
    assembled=C.assemble_ruled_pocket_surface(prepared['cut'],m8['vertices'],target_edge_length_m=prepared['target_edge'])
    contract=assembled['join_relaxation_contract']; relaxed=C.relax_join_rows(assembled['vertices'],zone=contract['zone'],above_row=contract['above_row'],join_rows=contract['join_rows'],reference_vertices=m8['vertices'],reference_faces=prepared['cut']['cloth']['faces'],rows=2,iterations=10)
    raw_assembled=C.assemble_ruled_pocket_surface(prepared['cut'],prepared['offset']['vertices'],target_edge_length_m=prepared['target_edge'])
    raw_contract=raw_assembled['join_relaxation_contract']; raw_relaxed=C.relax_join_rows(raw_assembled['vertices'],zone=raw_contract['zone'],above_row=raw_contract['above_row'],join_rows=raw_contract['join_rows'],reference_vertices=prepared['offset']['vertices'],reference_faces=prepared['cut']['cloth']['faces'],rows=2,iterations=10)
    zone,boundary=vertex_partition(assembled['faces'],assembled['face_zone'],len(relaxed['vertices']))
    protected=boundary.copy()
    for row in [contract['above_row'],*contract['join_rows']]: protected[np.asarray(row,np.int64)]=True
    for loop in D.boundary_loops_tri(np.asarray(assembled['faces'],np.int64)): protected[np.asarray(loop,np.int64)]=True
    derived=C.derive_whole_surface(relaxed['vertices'],assembled['faces'],target_faces=E.TARGET_FACES)
    vertex_zones=np.asarray(assembled['face_zone'],object)[np.asarray(derived['source_face_ids'],np.int64)]
    closed=C.close_small_holes(derived['vertices'],derived['faces'],max_vertices=6,declared_interface_count=4,vertex_zones=vertex_zones)
    points=np.asarray(closed['vertices'],float); faces=np.asarray(closed['faces'],np.int64); face_zones=majority_face_zones(faces,vertex_zones)
    order=['G4','G2_POST_S2','G3','relief_smoothness_bounds','stretch','tris','correspondence']; table={'order':order}
    faults=D.directed_edge_faults(faces); components,_=D.components(faces); p=[]
    if components!=1:p.append(f'delivered surface has {components} components')
    if faults['same_direction_twice']:p.append('delivered surface has same-direction edges')
    if faults['non_manifold_edges']:p.append('delivered surface has non-manifold edges')
    table['G4']={'status':'PASS' if not p else 'FAIL','measurements':{'connected_components':int(components),**faults,'s2':derived['report']},'problems':p}
    delivered={'vertices':points,'faces':faces,'source_face_ids':derived['source_face_ids']}
    loft_faces=E._delivered_zone_faces(delivered,assembled['face_zone'],(C.AUTHORED_UNDER_GARMENT_LOFT,)); g2=C.band_quality(points,faces,loft_faces); p2=C.source_band_row_problems('authored-under-garment-loft',g2)
    table['G2_POST_S2']={'status':'PASS' if not p2 else 'FAIL','measurements':g2,'problems':p2}
    rings=None;p3=[]
    if not (p or p2):
        try:rings=C.classify_boundary_rings(points,faces)
        except (RuntimeError,ValueError) as exc:p3.append(str(exc))
    else:p3.append('not measured after earlier frozen red')
    census=C._boundary_loop_census(points,faces,vertex_zones=vertex_zones,declared_interface_count=4)
    table['G3']={'status':'PASS' if not p3 else 'FAIL','measurements':{'classified_rings':rings,'loop_census':census},'problems':p3}
    stopped=bool(p or p2 or p3); relief=None; zone_metric=None; bounds=None; combined=[]
    if not stopped:
        exposed_faces=np.flatnonzero(np.asarray(assembled['face_zone'],object)==C.EXPOSED_ZONE); exposed_vertices=np.unique(np.asarray(assembled['faces'],np.int64)[exposed_faces].ravel()); bands={name:tuple(row['value']) for name,row in prepared['parameters']['parameters']['relief_bands_3d'].items()}; open_edges=set()
        for value in rings.values():
            loops=value if value and isinstance(value[0],list) else [value]
            for loop in loops:open_edges.update((loop[i],loop[(i+1)%len(loop)]) for i in range(len(loop)))
        authored=face_zones!=C.EXPOSED_ZONE
        relief=c5_torso.relief_metrics(points,faces,np.asarray(relaxed['vertices'],float),D.tri_vertex_normals(np.asarray(relaxed['vertices'],float),np.asarray(assembled['faces'],np.int64)),exposed_vertices,authored_face=authored,declared_open_edges=open_edges,bands=bands,source_faces=np.asarray(assembled['faces'],np.int64)); combined.extend(c5_compat.relief_problems(relief))
        zone_metric=C.garment_zone_smoothness_metrics_v1(points,faces,face_zones); combined.extend(C.garment_zone_smoothness_problems({'garment_zone_smoothness':zone_metric}))
        delivered_zone=vertex_zones==C.UNDER_GARMENT_ZONE
        raw_surface=D.SourceSurface(np.asarray(raw_relaxed['vertices'],float),np.asarray(raw_assembled['faces'],np.int64)); raw_q,_,_=raw_surface.closest(points[delivered_zone],k=48)
        cloth_surface=D.SourceSurface(np.asarray(prepared['cut']['cloth']['vertices'],float),np.asarray(prepared['cut']['cloth']['faces'],np.int64)); cloth_q,_,cloth_f=cloth_surface.closest(points[delivered_zone],k=48); cloth_n=cloth_surface.N[cloth_f]
        signed=np.einsum('ij,ij->i',points[delivered_zone]-cloth_q,cloth_n)*1000.0; inward=np.einsum('ij,ij->i',raw_q-points[delivered_zone],cloth_n)*1000.0
        wrinkle=float(m8['report']['raw_wrinkle_amplitude_p95_mm'])
        bounds={'max_signed_outside_mm':float(signed.max(initial=-1e9)),'max_inward_deviation_from_raw_offset_mm':float(np.maximum(inward,0).max(initial=0.0)),'raw_offset_deviation_max_mm':float(np.linalg.norm(points[delivered_zone]-raw_q,axis=1).max(initial=0.0)*1000.0),'raw_offset_deviation_p99_mm':float(np.percentile(np.linalg.norm(points[delivered_zone]-raw_q,axis=1)*1000.0,99)),'measured_wrinkle_depth_mm':wrinkle,'t_mean_mm':float(m8['report']['t_mean_mm']),'t_zone_mm':float(m8['report']['t_zone_mm'])}
        combined.extend(C.under_garment_zone_bounds_problems({'under_garment_zone_bounds':bounds}))
    table['relief_smoothness_bounds']={'status':'NOT_RUN_AFTER_FROZEN_RED' if stopped else ('PASS' if not combined else 'FAIL'),'measurements':{'relief':relief,'garment_zone_smoothness':zone_metric,'under_garment_zone_bounds':bounds,'M8':m8['report']},'problems':combined}
    stopped=stopped or bool(combined); stop=next((name for name in order[:4] if table[name]['status']=='FAIL'),None)
    for name in order[4:]:table[name]={'status':f'NOT_RUN_AFTER_{stop}' if stopped else 'PENDING','problems':[]}
    table['all_green']=False;table['c007_launch']='REFUSED_NOT_ALL_GREEN';blocker=table[stop]['problems'][0] if stop else 'remaining frozen proof stages pending'
    ledger.update({'source_sha256':prepared['authority']['glb_sha256'],'source_task_id':prepared['authority']['meshy_task_id'],'parameters_sha256':prepared['parameters']['sha256'],'M1':{'finding':'INTRINSIC_CANDIDATE_ONLY','method':'one-ring normal high-pass RMS','gate_definition_changed':False},'M8':m8['report'],'plan_table':table,'all_green_host_plan':False,'blocker':blocker,'blender_started':False,'c007':'NOT_STARTED'}); ledger['experiments'][0]={'id':'M8_SMOOTH_THEN_OFFSET','status':'STOP_FIRST_RED' if stopped else 'KEEP_LOCAL_GREEN','M8':m8['report'],'G2_recheck':g2,'bounds':bounds};write(ledger)
    (OUT/'REPORT.md').write_text('# c007 morning smoothness report\n\n'+json.dumps({'M1':ledger['M1'],'M8':m8['report'],'plan_table':table,'blocker':blocker},indent=2)+'\n','utf-8',newline='\n')
    print(json.dumps({'M1':ledger['M1'],'M8':m8['report'],'G2':g2,'plan_table':table,'blocker':blocker,'blender_started':False},indent=2));return 1 if stopped else 2
if __name__=='__main__':raise SystemExit(main())
