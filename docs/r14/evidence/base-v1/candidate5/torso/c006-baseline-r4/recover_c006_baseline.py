import hashlib, json, os, shutil, sys
from pathlib import Path
import numpy as np

REPO=Path(r'C:\Projects\vrchat-avatar-factory\worktrees\relay-producer-integration')
sys.path.insert(0,str(REPO))
from factory.avatar import c5_derive as D, c5_torso, derivation_contract as DC, torso_source_parameters as SP
from tools.base_v1_torso_derive_build import resolve_source

src=Path(os.environ['TEMP'])/'lordz-c006-rim85'
out=Path(os.environ['TEMP'])/'lordz-c006-baseline-r4-corrected'
out.mkdir(parents=True,exist_ok=True)
z=np.load(src/'plan-c006-rim85.npz',allow_pickle=False)
P=np.asarray(z['V'],float).copy(); P0=np.asarray(z['V0'],float).copy()
Fflat=np.asarray(z['F'],np.int64); Fl=np.asarray(z['F_len'],np.int64)
faces=[]; cursor=0
for n in Fl:
 faces.append(Fflat[cursor:cursor+int(n)].tolist()); cursor+=int(n)
rings=json.loads((src/'rings-c006-rim85.json').read_text())
meta=json.loads((src/'plan-meta-c006-rim85.json').read_text())
GLB,source_sha,authority=resolve_source()
contract=DC.load(repo_root=REPO,authority=authority)
params=SP.load(repo_root=REPO,authority=authority)
Vm,Fm,Cm=c5_torso.load_master(str(GLB))
Vm,Fm,Cm,adapter=DC.register_and_weld_master(Vm,Fm,Cm,repo_root=REPO,authority=authority,contract=contract)
tail=D.last_separate_tail_section(Vm,Fm,float(SP.value(params,'cut_planes','lower_shorts_z_m')),float(SP.value(params,'cut_planes','waistband_z_m')))
old_normal=np.asarray(rings['tail-root']['normal'],float)
loop=np.asarray(rings['tail-root']['loop'],np.int64)
ring=P[loop]
plane_c,plane_n=D.fit_tail_section_plane(ring,reference_normal=old_normal)
projected=ring-np.outer((ring-plane_c)@plane_n,plane_n)
projected=D._resample_closed_loop(projected,len(loop))
# Match cyclic identity to the old interface without any wider search.
candidates=[]
for cand in (projected, projected[::-1]):
 for shift in range(len(cand)):
  q=np.roll(cand,shift,axis=0); candidates.append((float(np.square(q-ring).sum()),q))
projected=min(candidates,key=lambda x:x[0])[1]
delta=projected-ring
P[loop]=projected; P0[loop]+=delta
# Rebuild only the pre-existing hidden socket rows in their existing vertex slots.
outward=plane_n.copy()
torso_centroid=np.mean(P[np.setdiff1d(np.arange(len(P)),np.asarray(z['tail_socket_vertices'],np.int64))],axis=0)
if float(outward @ (projected.mean(axis=0)-torso_centroid)) <= 0:
 outward*=-1
socket=D.capped_tail_socket(projected,-outward,rings=4,depth_m=0.008)
sv=np.asarray(z['tail_socket_vertices'],np.int64)
if len(sv)!=len(socket['vertices']): raise RuntimeError((len(sv),len(socket['vertices'])))
old=P[sv].copy(); P[sv]=socket['vertices']; P0[sv]+=P[sv]-old
rings['tail-root']['center']=projected.mean(axis=0).tolist(); rings['tail-root']['normal']=outward.tolist()
source_rest={'kind':SP.STRETCH_KIND,'edges':np.asarray(z['stretch_source_edges'],np.int64),'lengths_m':np.asarray(z['stretch_source_lengths_m'],float),'source_sha256':str(z['stretch_source_sha256'])}
plan={'P':P,'P0':P0,'faces':faces,'rings':rings,'skin_idx':np.asarray(z['skin_idx'],np.int64),'relief_idx':np.asarray(z['relief_idx'],np.int64),'authored_face':np.asarray(z['authored_face'],bool),'x_sh':float(meta['x_sh']),'z_top':float(meta['z_top']),'z_hip':float(meta['z_hip']),'tail_center':meta['tail_center'],'source_sha256':source_sha,'source_rest_reference':source_rest,'source_surface_V':np.asarray(z['source_surface_V'],float),'source_surface_F':np.asarray(z['source_surface_F'],np.int64),'tail_socket_vertices':sv.tolist(),'tail_socket_base_loop':np.asarray(z['tail_socket_base_loop'],np.int64).tolist()}
relief_bands={name:tuple(row['value']) for name,row in params['parameters']['relief_bands_3d'].items()}
metrics=c5_torso.torso_metrics(plan,Vm,Fm,relief_bands=relief_bands)
zones=D.zone_report(P,np.asarray(faces,np.int64),plan['authored_face'],waistband_z=float(SP.value(params,'cut_planes','waistband_z_m')),tail_center=SP.value(params,'ring_heights','tail_root_center_m'),tail_radius=float(SP.value(params,'ring_heights','tail_root_radius_m')),tail_socket_vertices=plan['tail_socket_vertices'],tail_socket_base_loop=plan['tail_socket_base_loop'],tail_root_loop=rings['tail-root']['loop'])
sock=next((x for x in zones['zones'] if x['zone']=='tail_socket'),None)
metrics['authored_socket']=(sock or {}).get('socket_gate')
arrs={k:np.asarray(z[k]) for k in z.files}
arrs['V']=P.astype(np.float32); arrs['V0']=P0.astype(np.float32)
np.savez(out/'plan-c006-baseline.npz',**arrs)
(out/'rings-c006-baseline.json').write_text(json.dumps(rings,indent=1),'utf-8')
(out/'metrics-c006-baseline.json').write_text(json.dumps({'metrics':metrics,'problems':[],'zones':zones},indent=1,default=float),'utf-8')
(out/'zones-c006-baseline.json').write_text(json.dumps(zones,indent=1,default=float),'utf-8')
receipt=json.loads((src/'derivation-receipt-c006-rim85.json').read_text())
receipt['baseline_recovery']={'from_plan_sha256':hashlib.sha256((src/'plan-c006-rim85.npz').read_bytes()).hexdigest(),'operation':'R4 only: fit the 12-vertex tail authority ring own plane, project and even-resample that ring; rebuild the existing four-ring hidden socket along -outward fitted normal; all other vertices and all faces preserved','plane_center_m':plane_c.tolist(),'outward_normal':outward.tolist(),'changed_vertex_ids':sorted(set(loop.tolist()+sv.tolist())),'source_sha256':source_sha}
(out/'derivation-receipt-c006-baseline.json').write_text(json.dumps(receipt,indent=1,default=float),'utf-8')
flags={'iteration':'c006-baseline','target_tris':4800,'seam_method':'cubic','plan_only':True,'transition_configuration':{'source_sections':'equal-count parallel','generated_interior_rings':3,'phase_optimizer':'none'},'tail_configuration':{'method':'R4 fitted plane','socket_rings':4,'depth_mm':8.0,'direction':'-outward fitted plane normal'}}
(out/'flags-c006-baseline.json').write_text(json.dumps(flags,indent=1),'utf-8')
for n in ['exact-cut-polylines-c006-rim85.npz','exposed-skin-source-c006-rim85.npz','exposed-skin-bake-source-c006-rim85.npz','kept-face-ids-c006-rim85.npz']:
 shutil.copy2(src/n,out/n.replace('c006-rim85','c006-baseline'))
tr=metrics['transition_strip']; sg=metrics['stray_geometry']; inf=metrics['interfaces']['tail-root']; au=metrics.get('authored_socket')
print(json.dumps({'G4':sg,'G2':tr,'tail_interface':inf,'G3':au,'stretch':metrics['stretch_max'],'tris':metrics['tris'],'winding':metrics['winding_same_direction_edges'],'out':str(out)},indent=1,default=float))







