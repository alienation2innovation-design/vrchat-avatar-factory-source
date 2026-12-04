"""Bounded independent consistency controls; no model mutation or Blender."""
from inspect_local import *
from derive import fit_sphere
from mouth_surface import bary

def main():
    p,uv,n,f,image,m,points=load();p=p.astype(float)
    d=json.loads((OUT/'contours.json').read_text());mouth=json.loads((OUT/'mouth-surface-guide.json').read_text())
    assert d['source']['sha256']==mouth['source_sha256']==sha(SOURCE)==SHA
    assert d['measurement_sha256']==mouth['measurement_sha256']==sha(MEASURE)
    xyz,inv=np.unique(p,axis=0,return_inverse=True);gf=inv[f]
    edges={tuple(e) for e in np.unique(np.sort(np.concatenate((gf[:,[0,1]],gf[:,[1,2]],gf[:,[2,0]])),axis=1),axis=0)}
    controls=[]
    # Known sphere verifies numerical fit plumbing only, not the anatomical hypothesis.
    center=np.array([.3,-.4,.2]);radius=.017
    phi=np.linspace(.2,2.8,7);theta=np.linspace(0,6.,9)
    rows=np.array([[np.sin(a)*np.cos(b),np.sin(a)*np.sin(b),np.cos(a)] for a in phi for b in theta])
    fit=fit_sphere(rows*radius+center)
    assert abs(fit['radius_source_units']-radius)<1e-10 and np.linalg.norm(np.array(fit['center_raw_xyz'])-center)<1e-10
    controls.append('known sphere recovered within 1e-10 source units')
    eyechecks={}
    def records_ok(records,closed):
        ids=[r['geometric_vertex_id'] for r in records]
        assert len(ids)==len(set(ids))
        for row in records:
            g=row['geometric_vertex_id'];rr=row['render_vertex_ids'];assert rr==np.flatnonzero(inv==g).tolist()
            assert np.array_equal(p[rr],np.tile(row['raw_xyz'],(len(rr),1)))
            assert np.array_equal(uv[rr],np.array(row['render_uvs']))
        pairs=list(zip(ids,ids[1:]))+([(ids[-1],ids[0])] if closed else [])
        assert all(tuple(sorted(pair)) in edges for pair in pairs)
        return {'vertices':len(ids),'original_edges_only':True,'all_seam_copies_retained':True,
                'vertices_with_multiple_render_copies':sum(len(r['render_vertex_ids'])>1 for r in records),
                'path_length_source_units':float(sum(np.linalg.norm(xyz[a]-xyz[b]) for a,b in pairs))}
    for side,item in d['eyes'].items():
        check=records_ok(item['anchor_contour'],True)
        check['anchor_snap_error_max']=max(a['snap_error'] for a in item['anchors'])
        check['color_boundary_loops']=[records_ok(rows,True) for rows in item['patch_boundary_loops']]
        check['color_boundary_bad_degree']=item['patch_boundary_bad_degree']
        eyechecks[side]=check
    mouthcheck=records_ok(d['mouth']['ordered_seam'],False)
    maxerr=0.;faceids=[]
    for path in mouth['paths']:
        assert np.linalg.norm(np.array(path['segments'][0]['endpoint_raw_xyz'][0])-points[path['from_label']])<1e-12
        assert np.linalg.norm(np.array(path['segments'][-1]['endpoint_raw_xyz'][1])-points[path['to_label']])<1e-12
        last=None
        for seg in path['segments']:
            fid=seg['source_triangle_id'];assert seg['source_render_vertex_ids']==f[fid].tolist()
            weights=np.array(seg['endpoint_barycentrics']);qq=np.array(seg['endpoint_raw_xyz'])
            assert weights.min()>-1e-10 and weights.max()<1+1e-10 and np.allclose(weights.sum(1),1,atol=1e-12,rtol=0)
            err=float(np.linalg.norm(weights@p[f[fid]]-qq,axis=1).max());maxerr=max(maxerr,err);assert err<1e-10
            assert np.allclose(weights@uv[f[fid]],seg['endpoint_uv'],atol=1e-12,rtol=0)
            if last is not None:assert np.linalg.norm(last-qq[0])<1e-12
            last=qq[1];faceids.append(fid)
    classes=mouth['bounded_lip_side_candidates'];assert not(set(classes['upper_face_ids'])&set(classes['lower_face_ids']))
    assert classes['seeds']['upper_lip_midline_surface']['side']=='upper' and classes['seeds']['lower_lip_midline_surface']['side']=='lower'
    result={'status':'CONSISTENCY_CHECKED_NOT_AUTHORING_APPROVED','acceptance_gate':False,'controls':controls,
            'source_postflight_sha256':sha(SOURCE),'eyes':eyechecks,'mouth_edge_path':mouthcheck,
            'mouth_surface_guide':{'segments':len(faceids),'unique_source_faces':len(set(faceids)),
                'max_reconstruction_error_source_units':maxerr,'UV_interpolation_consistent':True,'root_picks_exact_endpoints':True,
                'upper_lower_candidate_face_sets_disjoint':True},
            'bindings':{p.name:sha(p) for p in (OUT/'contours.json',OUT/'mouth-surface-guide.json',OUT/'derive.py',OUT/'mouth_surface.py',OUT/'inspect_local.py')}}
    (OUT/'checked.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
