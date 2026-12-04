"""Geometry and class regressions for the delegated offline classifier successor."""
import importlib.util
import os
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

SOURCE = Path(__file__).resolve().parents[3] / "tools" / "phase" / "skin_opening_classifier.py"
spec = importlib.util.spec_from_file_location('qualified_classifier_test', SOURCE)
cf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cf)


def sleeve(offset=0.0):
    n = 32
    a = np.arange(n)*2*np.pi/n
    ring = np.c_[np.cos(a), np.sin(a), np.zeros(n)]
    v = np.vstack([ring, ring+[0,0,1]])+[offset,0,0]
    t = np.array([[i,(i+1)%n,n+(i+1)%n] for i in range(n)] + [[i,n+(i+1)%n,n+i] for i in range(n)])
    return v,t


def test_opened_pose_cannot_be_reported_as_an_opening():
    r,t = sleeve()
    tubes = cf.Tubes(r,t)
    p = r.copy();p[0]=p[1]
    q = np.array([[-.9,0,.5]])
    assert cf.classify(q,q,tubes.surfaces(p),tubes.surfaces(r)).tolist()==[2]


def test_pose_validity_does_not_drop_or_repair_the_other_component():
    a,t = sleeve();b,u = sleeve(4)
    r = np.vstack([a,b]); tri=np.vstack([t,u+len(a)])
    tubes=cf.Tubes(r,tri)
    p=r.copy();p[0]=p[1]
    qp=np.array([[-.9,0,.5],[5.1,0,.5],[4.9,0,1.1]])
    qr=np.array([[-.9,0,.5],[4.9,0,.5],[4.9,0,.5]])
    assert cf.classify(qp,qr,tubes.surfaces(p),tubes.surfaces(r)).tolist()==[2,1,3]


def test_valid_controls_still_classify_side_cap_and_inside():
    r,t=sleeve();tubes=cf.Tubes(r,t);s=tubes.surfaces(r)
    qp=np.array([[1.1,0,.5],[.9,0,1.1],[.9,0,.5]])
    qr=np.array([[.9,0,.5]]*3)
    assert cf.classify(qp,qr,s,s).tolist()==[1,3,3]


@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_nonfinite_rest_coordinates_refused(bad):
    r,t=sleeve();r[0,0]=bad
    with pytest.raises(ValueError):cf.Tubes(r,t)


@pytest.mark.parametrize('bad',[np.nan,np.inf,-np.inf])
def test_nonfinite_pose_coordinates_refused(bad):
    r,t=sleeve();tubes=cf.Tubes(r,t);r[0,0]=bad
    with pytest.raises(ValueError):tubes.surfaces(r)


@pytest.mark.parametrize('kind',['negative','fractional','out_of_range'])
def test_bad_face_indices_refused(kind):
    r,t=sleeve()
    if kind=='fractional':t=t.astype(float);t[0,0]=.5
    elif kind=='negative':t[0,0]=-1
    else:t[0,0]=len(r)
    with pytest.raises(ValueError):cf.Tubes(r,t)


def test_wrong_vertex_shape_refused():
    r,t=sleeve()
    with pytest.raises(ValueError):cf.Tubes(np.c_[r,np.ones(len(r))],t)


def test_pose_vertex_count_changed_refused():
    r,t=sleeve();tubes=cf.Tubes(r,t)
    with pytest.raises(ValueError):tubes.surfaces(np.vstack([r,[[0,0,0]]]))


def test_nonfinite_query_is_not_an_opening():
    r,t=sleeve();s=cf.Tubes(r,t).surfaces(r)
    with pytest.raises(ValueError):cf.classify(np.array([[np.nan,0,.5]]),np.array([[.9,0,.5]]),s,s)


def test_surface_pair_count_mismatch_refused():
    r,t=sleeve();s=cf.Tubes(r,t).surfaces(r);q=np.array([[.9,0,.5]])
    with pytest.raises(ValueError):cf.classify(q,q,[],s)


def test_query_pair_count_mismatch_refused():
    r,t=sleeve();s=cf.Tubes(r,t).surfaces(r)
    with pytest.raises(ValueError):cf.classify(np.array([[.9,0,.5]]),np.array([[.9,0,.5]]*2),s,s)


def test_exact_distances_keep_far_centroid_and_collinear_controls():
    v=[[-1.,-1.,.001],[10.,-1.,.001],[-1.,10.,.001]];t=[[0,1,2]]
    for i in range(32):
        x=(i-16)*.0001;k=len(v)
        v += [[x-.001,-.001,.1],[x+.001,-.001,.1],[x,.001,.1]];t += [[k,k+1,k+2]]
    assert cf.tri_dist(np.array([[0.,0.,0.]]),np.array(v),np.array(t))[0]==pytest.approx(.001)
    assert cf.tri_dist(np.array([[0.,.001,0.]]),np.array([[-1.,0.,0.],[0.,0.,0.],[1.,0.,0.]]),np.array([[0,1,2]]))[0]==pytest.approx(.001)


def test_folded_inward_mouth_distinguishes_crossed_cloth_from_open_hole():
    # A simple annular fold, no intersecting triangles: the upper lip turns
    # inwards from radius 1 at z=1 to radius .5 at z=.7. At radius .75 the
    # cloth is z=.85, so the .92 sample has crossed cloth, not the cap/hole.
    n=32;a=np.arange(n)*2*np.pi/n
    ring=np.c_[np.cos(a),np.sin(a),np.zeros(n)]
    rest=np.vstack([ring,ring+[0,0,.7],ring+[0,0,1]])
    pose=np.vstack([ring,ring+[0,0,1],ring*.5+[0,0,.7]])
    tri=[]
    for level in (0,1):
        for i in range(n):
            j=(i+1)%n;b=level*n
            tri.extend([[b+i,b+j,b+n+j],[b+i,b+n+j,b+n+i]])
    tubes=cf.Tubes(rest,np.array(tri))
    qp=np.array([[.75,0,.92],[.1,0,.82],[.75,0,.6]])
    qr=np.array([[.75,0,.5],[.1,0,.5],[.75,0,.5]])
    assert cf.classify(qp,qr,tubes.surfaces(pose),tubes.surfaces(rest)).tolist()==[1,3,3]


def test_empty_measurement_is_refused_instead_of_returning_a_zero_pose_packet():
    r,t=sleeve()
    body=np.array([[3,0,.4],[3,.1,.4],[3,0,.5]])
    with tempfile.TemporaryDirectory() as temp:
        d=Path(temp)
        (d/'geometry.json').write_text(json.dumps({'triangles':t.ravel().tolist(),'body_triangles':[0,1,2]}))
        for pose in ('rest','control'):
            r.astype('<f4').tofile(d/(pose+'_driven_V.f32'))
            body.astype('<f4').tofile(d/(pose+'_driven_body.f32'))
        with pytest.raises(ValueError):cf.run(d,['control'])
