"""Independent read-only attribution of root's live Relay face surface picks."""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
from scipy.spatial import cKDTree

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
sys.path.insert(0, str(ROOT))
from factory.dcc.gltfcheck import load_document, read_accessor

SOURCE = ROOT/'builds/_vault/generation/meshy/01a1027c-a3c7-727e-bb6a-4287a3b87bbe/model.glb'
SOURCE_HASH = '6add39995c5253f28ed5923450aeec23f0f4691658af91b4c5c7290ec023b140'
PICKS = OUT/'live-picks.json'
CAPTURE = OUT/'live-face.png'
FRAME = np.array([[1,0,0], [0,0,-1], [0,1,0]], dtype=float)
NEAR = 2e-7  # diagnostic ambiguity neighbourhood in source units, not anatomical tolerance


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def unit(a):
    a = np.asarray(a, dtype=float)
    lengths = np.linalg.norm(a, axis=-1, keepdims=True)
    assert np.all(lengths > 0)
    return a/lengths


def angle(a,b):
    return float(np.degrees(np.arccos(np.clip(unit(a)@unit(b),-1,1))))


def pair(a,b):
    delta=np.asarray(b)-a
    return {'endpoints_raw_gltf_xyz':[a,b],
            'endpoints_blender_xyz':[(FRAME@np.asarray(a)).tolist(),(FRAME@np.asarray(b)).tolist()],
            'delta_raw_gltf_xyz':delta.tolist(),'delta_blender_xyz':(FRAME@delta).tolist(),
            'distance_source_units':float(np.linalg.norm(delta)),
            'front_xy_projected_span_source_units':float(np.linalg.norm(delta[:2])),
            'absolute_raw_x_span':float(abs(delta[0])),
            'absolute_raw_y_span':float(abs(delta[1]))}


def closest_points(triangles, points):
    """Float64 interior-plane or clamped-edge minimum; no dimensioned region epsilon."""
    a=triangles[:,0]; ab=triangles[:,1]-a; ac=triangles[:,2]-a
    cross=np.cross(ab,ac); squared=np.sum(cross*cross,axis=1)
    assert (squared>0).all(), 'Degenerate source triangle requires explicit handling'
    delta=points-a
    b1=np.sum(np.cross(delta,ac)*cross,axis=1)/squared
    b2=np.sum(np.cross(ab,delta)*cross,axis=1)/squared
    bary=np.column_stack((1-b1-b2,b1,b2))
    projection=np.sum(triangles*bary[:,:,None],axis=1)
    distance=np.linalg.norm(projection-points,axis=1)
    distance[(bary<0).any(axis=1)]=np.inf
    for i,j in ((0,1),(1,2),(2,0)):
        edge=triangles[:,j]-triangles[:,i]
        denom=np.sum(edge*edge,axis=1); assert (denom>0).all()
        t=np.clip(np.sum((points-triangles[:,i])*edge,axis=1)/denom,0,1)
        candidate=triangles[:,i]+t[:,None]*edge
        d=np.linalg.norm(candidate-points,axis=1)
        take=d<distance
        projection[take]=candidate[take]; distance[take]=d[take]
        bary[take]=0; bary[take,i]=1-t[take]; bary[take,j]=t[take]
    assert np.isfinite(projection).all() and np.isfinite(distance).all()
    assert (bary>=0).all() and (bary<=1).all()
    assert np.max(np.linalg.norm(np.sum(triangles*bary[:,:,None],axis=1)-projection,axis=1))<1e-12
    return projection,bary


def controls():
    cases=0
    for scale in (1.,1e-3,1e-6):
        triangle=np.array([[[0.,0.,0.],[scale,0.,0.],[0.,scale,0.]]])
        for query,expected in (([.2,.3,.4],[.2,.3,0.]),([-.1,.3,.2],[0.,.3,0.]),
                               ([.8,.8,.2],[.5,.5,0.]),([1.2,-.2,0.],[1.,0.,0.])):
            close,_=closest_points(triangle,np.array([query])*scale)
            assert np.linalg.norm(close[0]-np.array(expected)*scale)<scale*1e-12
            cases+=1
    return cases


def main():
    started=time.monotonic()
    numerical_control_count=controls()
    hashes={str(p.relative_to(ROOT)):sha(p) for p in (SOURCE,PICKS,CAPTURE)}
    assert hashes[str(SOURCE.relative_to(ROOT))]==SOURCE_HASH
    picks=json.loads(PICKS.read_text())
    assert picks['product']=='relay' and picks['source_sha256']==SOURCE_HASH
    rows=picks['picks']; assert len(rows)==15
    assert len({r['label'] for r in rows})==len(rows)
    for r in rows:
        assert r['sample']['side']=='source' and r['sample']['sha256']==SOURCE_HASH
    document,buffers=load_document(SOURCE)
    assert len(document['nodes'])==1 and document['nodes'][0]['matrix']==np.eye(4).ravel().tolist()
    primitive=document['meshes'][0]['primitives'][0]
    positions=read_accessor(document,buffers,primitive['attributes']['POSITION'],'POSITION').astype(float)
    uv=read_accessor(document,buffers,primitive['attributes']['TEXCOORD_0'],'TEXCOORD_0').astype(float)
    normals=read_accessor(document,buffers,primitive['attributes']['NORMAL'],'NORMAL').astype(float)
    faces=read_accessor(document,buffers,primitive['indices'],'indices').astype(np.int64).reshape(-1,3)
    triangles=positions[faces]
    centres=triangles.mean(axis=1)
    radii=np.linalg.norm(triangles-centres[:,None,:],axis=2).max(axis=1)
    bucket_ids=np.floor(np.log2(np.maximum(radii,1e-12))).astype(int)
    buckets=[]
    for bid in np.unique(bucket_ids):
        ids=np.flatnonzero(bucket_ids==bid)
        buckets.append((ids,cKDTree(centres[ids]),float(radii[ids].max())))
    vertex_tree=cKDTree(positions)
    attributions=[]
    for row in rows:
        hit=row['sample']['hit']
        point=np.array([hit['position'][a] for a in 'xyz'])
        picked_uv=np.array([hit['uv'][a] for a in ('u','v')])
        picked_normal=unit([hit['normal'][a] for a in 'xyz'])
        upper=float(vertex_tree.query(point)[0])
        ids=np.concatenate([bucket[tree.query_ball_point(point,upper+rmax+NEAR+1e-10)]
                            for bucket,tree,rmax in buckets]).astype(np.int64)
        assert len(ids)>0
        close,bary=closest_points(triangles[ids],np.tile(point,(len(ids),1)))
        distances=np.linalg.norm(close-point,axis=1)
        assert np.isfinite(bary).all()
        best=int(np.argmin(distances)); minimum=float(distances[best])
        near=np.flatnonzero(distances<=minimum+NEAR)
        records=[]
        for index in near:
            face=int(ids[index]); weights=bary[index]
            assert (weights>=-1e-7).all() and (weights<=1+1e-7).all()
            normal=unit(np.sum(normals[faces[face]]*weights[:,None],axis=0))
            geometric=unit(np.cross(triangles[face,1]-triangles[face,0],triangles[face,2]-triangles[face,0]))
            uv_at=np.sum(uv[faces[face]]*weights[:,None],axis=0)
            records.append({'triangle_id':face,'render_vertex_ids':faces[face].tolist(),
                            'distance_source_units':float(distances[index]),
                            'closest_raw_gltf_xyz':close[index].tolist(),
                            'closest_blender_xyz':(FRAME@close[index]).tolist(),
                            'barycentrics_independent':weights.tolist(),
                            'interpolated_uv':uv_at.tolist(),
                            'uv_delta_from_viewer':(uv_at-picked_uv).tolist(),
                            'uv_distance_from_viewer':float(np.linalg.norm(uv_at-picked_uv)),
                            'interpolated_authored_normal_raw':normal.tolist(),
                            'interpolated_authored_normal_blender':(FRAME@normal).tolist(),
                            'geometric_face_normal_raw':geometric.tolist(),
                            'viewer_normal_vs_interpolated_normal_degrees':angle(picked_normal,normal),
                            'viewer_normal_vs_geometric_face_normal_degrees':angle(picked_normal,geometric),
                            'geometric_vs_interpolated_normal_degrees':angle(geometric,normal)})
        records.sort(key=lambda r:(r['distance_source_units'],r['triangle_id']))
        invalid=row['sample'].get('surface')
        invalid_bary=[float(v) for v in invalid.split()[-3:]] if isinstance(invalid,str) else None
        normals_near=np.array([r['interpolated_authored_normal_raw'] for r in records])
        normalspread=float(np.degrees(np.arccos(np.clip((normals_near@normals_near.T).min(),-1,1))))
        uvs=np.array([r['interpolated_uv'] for r in records])
        uvspread=float(np.linalg.norm(uvs[:,None,:]-uvs[None,:,:],axis=2).max())
        attributions.append({'label':row['label'],'root_pixel':row['pixel'],
                             'picked_raw_gltf_xyz':point.tolist(),'picked_blender_xyz':(FRAME@point).tolist(),
                             'viewer_uv':picked_uv.tolist(),'viewer_normal_raw':picked_normal.tolist(),
                             'candidate_triangles_checked':len(ids),'closest_triangle_id':int(ids[best]),
                             'minimum_surface_distance':minimum,'nearby_support_count':len(records),
                             'nearby_support_normal_spread_degrees':normalspread,'nearby_support_uv_spread':uvspread,
                             'independent_support':records,'viewer_surface_field_used':False,
                             'discarded_viewer_barycentrics':invalid_bary,
                             'discarded_barycentrics_outside_unit_interval':bool(invalid_bary and (min(invalid_bary)<0 or max(invalid_bary)>1))})
    points={r['label']:r['picked_raw_gltf_xyz'] for r in attributions}
    mouth={'corner_chord':pair(points['mouth_right_corner_surface'],points['mouth_left_corner_surface']),
           'upper_to_lower_lip_anchor_chord':pair(points['upper_lip_midline_surface'],points['lower_lip_midline_surface']),
           'upper_anchor_to_observed_closed_line':pair(points['upper_lip_midline_surface'],points['closed_mouth_line_midpoint_surface']),
           'observed_closed_line_to_lower_anchor':pair(points['closed_mouth_line_midpoint_surface'],points['lower_lip_midline_surface']),
           'interpretation':'Distances between root-selected visible surface anchors. Lip-anchor separation is NOT an open-mouth gap, lip thickness, a planned incision or a jaw pivot.'}
    eyes={}
    for side in ('right','left'):
        iris=np.asarray(points[side+'_visible_iris_center_surface'])
        inner=np.asarray(points[side+'_eye_inner_corner_surface']); outer=np.asarray(points[side+'_eye_outer_corner_surface'])
        upper=np.asarray(points[side+'_upper_lid_midpoint_surface']); lower=np.asarray(points[side+'_lower_lid_midpoint_surface'])
        centre=(inner+outer)*.5
        eyes[side]={'observed_opening_corner_chord':pair(inner.tolist(),outer.tolist()),
                    'observed_upper_lower_lid_anchor_chord':pair(upper.tolist(),lower.tolist()),
                    'iris_surface_raw_gltf_xyz':iris.tolist(),'iris_surface_blender_xyz':(FRAME@iris).tolist(),
                    'iris_minus_corner_midpoint_raw_gltf_xyz':(iris-centre).tolist(),
                    'iris_minus_corner_midpoint_blender_xyz':(FRAME@(iris-centre)).tolist(),
                    'interpretation':'Observed eye/lid footprint on original source surface; not a certified aperture, eyeball radius, eyeball pivot, cut boundary or blink shape.'}
    for rel,h in hashes.items(): assert sha(ROOT/rel)==h
    summary={'all_15_nearest_distance_below_1e_minus7':all(r['minimum_surface_distance']<1e-7 for r in attributions),
             'max_surface_distance_source_units':max(r['minimum_surface_distance'] for r in attributions),
             'max_uv_difference_from_nearest_support':max(r['independent_support'][0]['uv_distance_from_viewer'] for r in attributions),
             'max_nearby_support_count':max(r['nearby_support_count'] for r in attributions),
             'maximum_nearby_normal_spread_degrees':max(r['nearby_support_normal_spread_degrees'] for r in attributions),
             'maximum_nearby_uv_spread':max(r['nearby_support_uv_spread'] for r in attributions),
             'ignored_invalid_barycentric_strings':sum(r['discarded_barycentrics_outside_unit_interval'] for r in attributions),
             'inputs_unchanged_postflight':True,'numerical_closest_point_controls_passed':numerical_control_count}
    result={'schema':'relay-observed-face-surface-measurements/1','status':'READ_ONLY_SURFACE_ATTRIBUTION_NOT_RIG_AUTHORITY',
            'acceptance_gate':False,'input_hashes':hashes,'script_sha256':sha(__file__),
            'observation_authorship':{'picks':'Codex root operated live viewer; these 15 picks copied unchanged',
                                     'independent_audit':'relay_generation_audit re-attributed XYZ/UV to original mesh',
                                     'capture_inspection':'Worker viewed saved live-face.png; this is supporting capture review, not worker live operation'},
            'source_frame':{'raw':'Identity node transform, glTF Y up; raw +Z is face-front supported by observed capture',
                            'blender_from_raw':FRAME.tolist(),'units':'Body source units, unit-scale Blender import; physical calibration is not established'},
            'method':{'bounds':'Float64 source triangle centroid enclosing spheres bucketed by radius. For each pick query ALL buckets within nearest-source-vertex distance + bucket maximum radius + 2e-7 + 1e-10 padding; closest points then evaluated on every enumerated triangle.',
                      'bound_reason':'Nearest source vertex supplies a surface distance upper bound; every triangle closer than that bound plus the ambiguity radius has a centroid inside its corresponding query sphere.',
                      'point_triangle_distance':'Interior plane projection with float64 cross-product barycentrics, compared against all three clamped edge projections. No fixed dimensioned epsilon for triangle-region classification. Twelve controls across scales 1, .001 and .000001.',
                      'nearby_support_distance_epsilon_source_units':NEAR,
                      'surface_api':'All surface-address strings ignored, including their vertex IDs and barycentrics. XYZ selects support; independent UV provides corroboration.',
                      'normal_api':'Viewer hit normal is compared with both geometric face normal and interpolated authored vertex normal; it is not assumed to include shader/normal-map shading.',
                      'ambiguity':'All triangle supports within minimum distance plus 2e-7 are included. This is a numerical local-surface ambiguity threshold, not a claimed landmark picking uncertainty.'},
            'summary':summary,'surface_attribution':attributions,'observed_mouth':mouth,'observed_eyes':eyes,
            'inter_iris_surface_chord':pair(points['right_visible_iris_center_surface'],points['left_visible_iris_center_surface']),
            'limitations':['Root screen picks are approximate feature locations. Numerical surface attribution does not establish anatomical accuracy of the selected pixels.',
                           'Source is a single mesh primitive with no separate eye objects, skeleton or morph targets. Measurements do not prove operational mouth or gaze.',
                           'Both eyes are measured independently; no point, dimension or verdict is mirrored, borrowed or inferred from a fixed fraction.',
                           'Lip surface separation does not measure an actual mouth aperture or internal oral anatomy.',
                           'No Blender launch, source/model write, cut, bone placement, eyeball sphere fit, animation, human approval or runtime verification.'],
            'elapsed_seconds':time.monotonic()-started}
    with (OUT/'measurement.json').open('w',encoding='utf-8') as stream:
        json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'summary':summary,'mouth':mouth,'eyes':eyes,
                      'measurement_sha256':sha(OUT/'measurement.json'),'seconds':result['elapsed_seconds']},indent=2))


if __name__=='__main__': main()
