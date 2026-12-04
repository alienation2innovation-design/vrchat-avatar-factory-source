"""Finite Relay source supports and explicitly authored pivot proposals; no rig/model write."""
from source_supports import *

# Independently selected on the actual +Z source projection. These are authoring
# station choices, NOT extracted anatomy, proportions, mirrored data or verdicts.
BODY_STATIONS={
 'Hips':(0.001,.108),'Spine':(-.001,.300),'Chest':(.001,.470),'UpperChest':(0.,.559),
 'Neck':(-.001,.670),'Head':(.000,.703),'Jaw':(-.001,.736),
 'RightShoulder':(-.071,.600),'RightUpperArm':(-.193,.566),'RightLowerArm':(-.318,.355),
 'LeftShoulder':(.070,.603),'LeftUpperArm':(.196,.568),'LeftLowerArm':(.322,.356),
 'RightUpperLeg':(-.109,.084),'RightLowerLeg':(-.140,-.361),'RightFoot':(-.145,-.766),
 'LeftUpperLeg':(.110,.086),'LeftLowerLeg':(.145,-.364),'LeftFoot':(.146,-.765),
 'RightReceiverFin':(-.100,.839),'LeftReceiverFin':(.101,.840),
}
DONOR_STATIONS={
 'ThumbProximal':(-.105,-.055),'ThumbIntermediate':(-.235,.105),'ThumbDistal':(-.307,.240),
 'IndexProximal':(-.066,.390),'IndexIntermediate':(-.072,.573),'IndexDistal':(-.078,.727),
 'MiddleProximal':(.077,.405),'MiddleIntermediate':(.080,.602),'MiddleDistal':(.081,.789),
 'RingProximal':(.213,.377),'RingIntermediate':(.223,.568),'RingDistal':(.226,.721),
 'LittleProximal':(.333,.305),'LittleIntermediate':(.365,.462),'LittleDistal':(.374,.592),
}

def write(name,value):
 (OUT/name).write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8')

def main():
 assets={role:load(role) for role in SOURCES}; supports=[];pivots=[];inputs=[]
 def bind(relative):
  path=ROOT/relative;inputs.append({'path':relative,'sha256':sha(path)})
  return json.loads(path.read_text(encoding='utf-8'))
 old=bind('.local/relay-wrist-budget-20261003/picked-fit.json')
 left=bind('.local/relay-wrist-budget-20261003/left-picked-fit.json')
 palms=bind('.local/relay-wrist-budget-20261003/palm-confirmation.json')
 face=bind('docs/afgen/relay-face-measurements-20261003/measurement.json')
 faceguide=bind('docs/afgen/relay-face-contours-20261003/provenance.json')
 records=[]
 for group in old['attribution']:
  records.extend((('body' if group['role']=='body_original' else 'donor'),r) for r in group['picks'])
 records.extend(('body',r) for r in left['attribution'])
 records.extend((('body' if r['role']=='body_original' else 'donor'),r) for r in palms['palm_attribution'])
 for role,r in records:
  p,uv,n,f,_=assets[role];fid=r['source_triangle'];b=np.array(r['barycentrics_independent']);q=np.array(r['picked_xyz'])
  assert r['source_render_vertex_ids']==f[fid].tolist()
  surface=b@p[f[fid]];pick_distance=float(np.linalg.norm(surface-q))
  assert abs(pick_distance-r['distance_source_units'])<1e-10
  normal=b@n[f[fid]];normal/=np.linalg.norm(normal)
  supports.append({'id':r['label'],'role':role,'status':'ROOT_LIVE_PICK_REATTRIBUTED',
   'source_triangle_id':fid,'source_render_vertex_ids':f[fid].tolist(),'barycentrics':b.tolist(),
   'raw_xyz':surface.tolist(),'original_live_pick_xyz':q.tolist(),
   'original_pick_to_surface_distance_source_units':pick_distance,
   'uv':(b@uv[f[fid]]).tolist(),'normal':normal.tolist(),
   'numeric_reconstruction_error':float(np.linalg.norm(b@p[f[fid]]-surface)),
   'anatomical_uncertainty_source_units':None,'uncertainty_note':'Visible approximate pick; numerical surface attribution does not certify its anatomical label.'})
 for side in ('Right','Left'):
  rows=[r for r in supports if r['id'].startswith('body-'+side.lower()) and 'skin-distal-to-cuff' in r['id']]
  assert len(rows)==3
  # Design station from independently observed local skin, not the cuff edge.
  q=np.mean([r['raw_xyz'] for r in rows],axis=0)
  BODY_STATIONS[side+'Hand']=(float(q[0]),float(q[1]))

 def propose(role,name,xy,delta):
  p,uv,n,f,_=assets[role];samples=[];primary=[]
  for j,(dx,dy) in enumerate([(0,0),(-delta,0),(delta,0),(0,-delta),(0,delta)]):
   pair=[ray_support(p,uv,n,f,(xy[0]+dx,xy[1]+dy),front) for front in (True,False)]
   if any(r is None for r in pair):continue
   if j==0:
    for view,r in zip(('front','back'),pair):
     r.update(id=f'{role}-{name}-{view}',role=role,status='PROPOSED_SOURCE_SURFACE_STATION',
      uncertainty_note='XY station selected by source projection inspection; requires live confirmation. Surface hit is measured, station/anatomy label is authored.')
     supports.append(r);primary.append(r['id'])
   xyz=np.mean([r['raw_xyz'] for r in pair],axis=0)
   samples.append({'xy':[xy[0]+dx,xy[1]+dy],'enclosing_midpoint_raw_xyz':xyz.tolist(),
    'all_depth_crossings':pair[0]['all_ray_z'],'crossing_count':pair[0]['ray_intersection_count'],
    'span_source_units':pair[0]['raw_xyz'][2]-pair[1]['raw_xyz'][2]})
  assert len(primary)==2,('missing primary station',role,name)
  q=np.array(samples[0]['enclosing_midpoint_raw_xyz']);offset=np.array([r['enclosing_midpoint_raw_xyz'] for r in samples])-q
  pivots.append({'name':name,'role':role,'status':'PROPOSED_AUTHORED','raw_xyz':q.tolist(),
   'blender_xyz':[float(q[0]),float(-q[2]),float(q[1])],'surface_support_ids':primary,
   'authoring_rule':'Center the proposed joint/hinge depth between actual outer front/back source hits at the explicitly chosen local XY station.',
   'depth_profile_samples':samples,'station_probe_offset_source_units':delta,
   'sampled_center_shift_max_source_units':float(np.linalg.norm(offset,axis=1).max()),
   'anatomical_accuracy_source_units':None,
   'limits':'Depth enclosure is not a measured bone location or solid-inside test. Multiple crossings may represent a hollow shell; garment fit masks real anatomy. Proposal requires live review and local bend/clearance tests.'})
 for name,xy in BODY_STATIONS.items():propose('body',name,xy,.003)
 for name,xy in DONOR_STATIONS.items():propose('donor',name,xy,.006)

 # Eyes: a functional pivot/backing DESIGN, explicitly separate from the failed
 # source sphere fits. Preserve the visible source patch rather than replace it.
 points={r['label']:np.array(r['picked_raw_gltf_xyz']) for r in face['surface_attribution']}
 eyes=[]
 for side in ('right','left'):
  labels=[f'{side}_eye_inner_corner_surface',f'{side}_eye_outer_corner_surface',f'{side}_upper_lid_midpoint_surface',f'{side}_lower_lid_midpoint_surface']
  iris=points[f'{side}_visible_iris_center_surface'];rim=np.array([points[k] for k in labels]);extent=float(np.linalg.norm((rim-iris)[:,:2],axis=1).max())
  q=iris-np.array([0,0,extent])
  eyes.append({'name':side.title()+'Eye','status':'PROPOSED_AUTHORED_NOT_SPHERE_FIT','raw_xyz':q.tolist(),
   'blender_xyz':[float(q[0]),float(-q[2]),float(q[1])],
   'visible_iris_anchor':f'{side}_visible_iris_center_surface','rim_anchors':labels,
   'measured_max_front_projected_iris_to_rim_distance':extent,
   'chosen_pivot_retreat_source_units':extent,'chosen_retreat_direction_raw':[0,0,-1],
   'authoring_rule':'Initial functional rotation center retreats behind the observed visible iris by this side\'s measured projected opening extent. The equality is a new engineering design choice, not inferred anatomy or a fitted sphere.',
   'backing':'Retain/extract actual visible source iris patch and UVs, add only hidden backing and required new exposed sclera; do not substitute an untextured sphere.',
   'required_checks':['per-eye opening excludes lash if appropriate','pivot/backing lies clear of adjacent head/oral surface','gaze sweep and lid coverage','neutral source appearance and UV preserved'],
   'anatomical_accuracy_source_units':None,'accepted':False})

 finrois=[];finids={};p,uv,n,f,_=assets['body'];cent=p[f].mean(1)
 for name,limits in [('RightReceiverFin',[-.140,-.092,.835,.965]),('LeftReceiverFin',[.094,.140,.836,.966])]:
  mask=(cent[:,0]>=limits[0])&(cent[:,0]<=limits[1])&(cent[:,1]>=limits[2])&(cent[:,1]<=limits[3]);ids=np.flatnonzero(mask)
  finids[name]=ids.tolist()
  finrois.append({'name':name,'status':'PROVISIONAL_SPATIAL_ROI_NOT_FIN_EXTRACTION',
   'face_count':len(ids),'centroid_xy_bounds':limits,'proposed_pivot_ref':name,'proposed_hinge_axis_raw':[0,0,1],
   'axis_status':'AUTHORED initial front/back-axis hinge choice; permits lateral fin tilt; not measured anatomy',
   'required_check':'Live root must confirm attachment and finite connected fin ownership; box may include adjacent hair/headphone. Do not cut or rigid-weight the entire box.',
   'accepted_face_set':None,'collision_safe_angle_range':None})

 (OUT/'fin-spatial-roi-ids.json').write_text(json.dumps({'source_sha256':SOURCES['body'][1],'status':'PROVISIONAL_SPATIAL_ROI_NOT_FIN_EXTRACTION','regions':finids},separators=(',',':'))+'\n',encoding='utf-8')
 for roi in finrois:roi['source_face_ids_binding']={'path':'fin-spatial-roi-ids.json','sha256':sha(OUT/'fin-spatial-roi-ids.json'),'key':'regions.'+roi['name']}
 hierarchy=json.loads((ROOT/'contracts/identity/relay.json').read_text(encoding='utf-8'))
 bind('contracts/identity/relay.json')
 proposed={r['name']:r for r in pivots if r['role']=='body'}
 profile={'schema':'relay-finite-joint-input-proposal/1','product_id':'relay','lineage_id':'relay-v1',
  'scope':'READ_ONLY_PREPARATION_NO_MODEL_MUTATION','acceptance_gate':False,'units':'Raw source numeric units; donor has its own independent scale',
  'sources':{role:{'path':v[0],'sha256':v[1],'node':0,'mesh':0,'primitive':0,'material':0} for role,v in SOURCES.items()},
  'bindings':inputs,'supports':supports,'proposed_body_and_donor_pivots':pivots,'proposed_eye_pivots':eyes,
  'fin_regions':finrois,'source_anterior_direction_raw':[0,0,1],
  'donor_use':{'body_left':'Unreflected source donor; final fitted transform unresolved','body_right':'Explicit reflected derivative required; source support data must be transformed and measured on actual derivative, never invented/mirrored as missing anatomy','final_scale':None,'final_transforms':None},
  'required_body_bones':[{ 'name':name,'proposal_reference':name if name in proposed or name in ['LeftEye','RightEye'] else None,
    'unresolved':None if name in proposed or name in ['LeftEye','RightEye'] else ('Donor-space template available; final attachment transform and actual bilateral realization required' if any(k in name for k in ['Thumb','Index','Middle','Ring','Little']) else 'Forefoot pivot requires oblique/side shoe inspection; no visible anatomical toe hinge supplied') } for name in hierarchy['core_bones']['required']],
  'remaining_inputs':['final working mesh and remesh attribution','body/donor physical scale and final fit','actual wrist cut loops','confirmed fin face sets','final functional eye openings/backing clearances','jaw affected mask and cavity bounds','toe pivot choices after shoe-side inspection','all distal digit bone endpoints: three historical tip picks exist; thumb/ring tip and final endpoint choices require source review','rig weights and candidate-specific deformation evidence'],
  'limitations':['Proposed coordinates are technical authoring choices, not observed bones or a rig acceptance.','Both body sides have independent source rays; no missing side is mirrored.','Original face/render IDs cannot be reused on a remesh.','No skeletal, geometry, texture, UV, Blender, Unity or runtime change occurred.']}
 write('profile.json',profile)
 primary=[r for r in supports if r['status']=='ROOT_LIVE_PICK_REATTRIBUTED' or r['id'].endswith('-front')]
 overlay={'schema':'relay-source-joint-overlay-proposal/1','acceptance_gate':False,'original_sources_only':True,'sources':profile['sources'],
  'points':[{'id':r['id'],'source_role':r['role'],'source_sha256':SOURCES[r['role']][1],
    'group':('live-picks' if r['status']=='ROOT_LIVE_PICK_REATTRIBUTED' else 'proposed-stations'),
    'label':('Picked support: ' if r['status']=='ROOT_LIVE_PICK_REATTRIBUTED' else 'Proposed surface station: ')+r['id'],
    'position':r['raw_xyz'],'normal':r['normal'],'source_triangle_id':r['source_triangle_id']} for r in primary],
  'internal_pivots': [{'id':r['name'],'source_role':r['role'],'source_sha256':SOURCES[r['role']][1],'position':r['raw_xyz'],'label':'AUTHORED PIVOT PROPOSAL: '+r['name'],'display_style':'x-ray diagnostic marker; not a surface hotspot'} for r in pivots]+[{'id':r['name'],'source_role':'body','source_sha256':SOURCES['body'][1],'position':r['raw_xyz'],'label':'AUTHORED EYE PIVOT PROPOSAL: '+r['name'],'display_style':'x-ray diagnostic marker; not a surface hotspot'} for r in eyes],
  'viewer_requirements':['Do not modify geometry/material/camera controls','all overlays off by default','bind verified original SHA and matching load URL/property as in face overlay','hide on reduced model, wrong role or source mismatch','separate toggles for measured picks, proposed stations and x-ray pivot proposals','use display:block for point markers','never report a hidden internal marker as a surface hit']}
 write('overlay-proposal.json',overlay)
 maxerr=max(r['numeric_reconstruction_error'] for r in supports)
 for role,(path,h) in SOURCES.items():assert sha(ROOT/path)==h
 write('checked.json',{'status':'SOURCE_ADDRESSING_CHECKED_PROPOSALS_NOT_APPROVED','acceptance_gate':False,
  'source_hashes_unchanged':True,'support_count':len(supports),'existing_live_picks':sum(r['status']=='ROOT_LIVE_PICK_REATTRIBUTED' for r in supports),
  'body_pivots':sum(r['role']=='body' for r in pivots),'donor_pivots':sum(r['role']=='donor' for r in pivots),'eye_pivot_designs':len(eyes),
  'max_support_reconstruction_error_source_units':maxerr,'fin_spatial_roi_counts':{r['name']:r['face_count'] for r in finrois},
  'profile_sha256':sha(OUT/'profile.json'),'overlay_sha256':sha(OUT/'overlay-proposal.json'),
  'scripts':{n:sha(OUT/n) for n in ['source_supports.py','build_profile.py']}})
 print((OUT/'checked.json').read_text(encoding='utf-8'))

if __name__=='__main__':main()
